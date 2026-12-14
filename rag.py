"""Core RAG engine: chunking -> hybrid retrieval (dense + BM25) -> RRF -> LLM rerank -> grounded generation."""
import os, re, json, time, pickle, uuid, threading
from dataclasses import dataclass, asdict
import numpy as np
from rank_bm25 import BM25Okapi
from fastembed import TextEmbedding
from openai import OpenAI

DATA = os.getenv("DATA_DIR", "data"); os.makedirs(DATA, exist_ok=True)
INDEX_FILE = os.path.join(DATA, "index.pkl")
MODEL = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
RERANK = os.getenv("RERANK", "1") == "1"
MIN_SCORE = float(os.getenv("MIN_SCORE", "0.30"))  # cosine floor -> "I don't know" guardrail

_client = None
def llm():
    global _client
    if _client is None:
        _client = OpenAI(api_key=os.getenv("LLM_API_KEY", "missing"),
                         base_url=os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1"))
    return _client

_embedder = None
def embedder():
    global _embedder
    if _embedder is None:
        _embedder = TextEmbedding("BAAI/bge-small-en-v1.5")  # ONNX, ~130MB, fits Render free tier
    return _embedder

def embed(texts):
    v = np.array(list(embedder().embed(texts)), dtype="float32")
    return v / np.linalg.norm(v, axis=1, keepdims=True)

tok = lambda s: re.findall(r"\w+", s.lower())

@dataclass
class Chunk:
    id: str; doc_id: str; doc: str; page: int; text: str

def chunk_text(text, size=900, overlap=150):
    """Sentence-aware sliding window chunker."""
    sents = re.split(r"(?<=[.!?])\s+|\n{2,}", text)
    out, cur = [], ""
    for s in sents:
        if len(cur) + len(s) > size and cur:
            out.append(cur.strip()); cur = cur[-overlap:] + " "
        cur += s + " "
    if cur.strip(): out.append(cur.strip())
    return out

class Store:
    def __init__(self):
        self.lock = threading.Lock()
        self.chunks: list[Chunk] = []; self.vecs = np.zeros((0, 384), "float32"); self.bm25 = None
        if os.path.exists(INDEX_FILE):
            with open(INDEX_FILE, "rb") as f: self.chunks, self.vecs = pickle.load(f)
            self._bm()

    def _bm(self):
        self.bm25 = BM25Okapi([tok(c.text) for c in self.chunks]) if self.chunks else None

    def _save(self):
        with open(INDEX_FILE, "wb") as f: pickle.dump((self.chunks, self.vecs), f)

    def add(self, name, pages):
        doc_id = uuid.uuid4().hex[:8]; new = []
        for pno, txt in pages:
            for t in chunk_text(txt):
                new.append(Chunk(uuid.uuid4().hex[:8], doc_id, name, pno, t))
        if not new: raise ValueError("No extractable text")
        v = embed([c.text for c in new])
        with self.lock:
            self.chunks += new; self.vecs = np.vstack([self.vecs, v]); self._bm(); self._save()
        return doc_id, len(new)

    def remove(self, doc_id):
        with self.lock:
            keep = [i for i, c in enumerate(self.chunks) if c.doc_id != doc_id]
            self.chunks = [self.chunks[i] for i in keep]; self.vecs = self.vecs[keep] if keep else np.zeros((0, 384), "float32")
            self._bm(); self._save()

    def docs(self):
        d = {}
        for c in self.chunks:
            d.setdefault(c.doc_id, {"id": c.doc_id, "name": c.doc, "chunks": 0})["chunks"] += 1
        return list(d.values())

    def search(self, q, k=5, pool=20):
        """Hybrid retrieval: dense + BM25 fused with Reciprocal Rank Fusion."""
        if not self.chunks: return [], {}
        qv = embed([q])[0]; sims = self.vecs @ qv
        dense = np.argsort(-sims)[:pool]
        bm = self.bm25.get_scores(tok(q)); sparse = np.argsort(-bm)[:pool]
        rrf = {}
        for ranking in (dense, sparse):
            for r, i in enumerate(ranking): rrf[int(i)] = rrf.get(int(i), 0) + 1 / (60 + r)
        fused = sorted(rrf, key=rrf.get, reverse=True)[:12]
        hits = [{**asdict(self.chunks[i]), "cosine": round(float(sims[i]), 3), "rrf": round(rrf[i], 4)} for i in fused]
        return hits, {"top_cosine": float(sims.max())}

store = Store()

def chat_json(prompt, max_tokens=300):
    r = llm().chat.completions.create(model=MODEL, temperature=0, max_tokens=max_tokens,
                                      messages=[{"role": "user", "content": prompt}])
    return r.choices[0].message.content

def rewrite(question, history):
    """Condense follow-ups into standalone queries (conversational RAG)."""
    if not history: return question
    h = "\n".join(f"{m['role']}: {m['content'][:300]}" for m in history[-4:])
    try:
        return chat_json(f"Rewrite the last question as a standalone search query. Output only the query.\n\n{h}\nuser: {question}").strip()
    except Exception: return question

def rerank(q, hits, k=5):
    """LLM listwise reranker; falls back to RRF order on any failure."""
    if not RERANK or len(hits) <= k: return hits[:k]
    listing = "\n".join(f"[{i}] {h['text'][:350]}" for i, h in enumerate(hits))
    try:
        out = chat_json(f"Query: {q}\nRank passages by relevance. Return ONLY a JSON list of the {k} best indices, best first.\n{listing}")
        idx = [i for i in json.loads(re.search(r"\[.*?\]", out, re.S).group()) if isinstance(i, int) and i < len(hits)]
        return [hits[i] for i in dict.fromkeys(idx)][:k] or hits[:k]
    except Exception: return hits[:k]

SYSTEM = ("You answer ONLY from the provided context. Cite sources inline like [1], [2]. "
          "If the context lacks the answer, say you don't know. Be concise.")

def answer_stream(question, history):
    """Yields SSE-ready dicts: sources -> token* -> done(metrics)."""
    t0 = time.time(); m = {}
    q = rewrite(question, history); m["rewrite_ms"] = int((time.time() - t0) * 1000)
    t = time.time(); hits, info = store.search(q); m["retrieve_ms"] = int((time.time() - t) * 1000)
    if not hits or info["top_cosine"] < MIN_SCORE:
        yield {"type": "token", "data": "I couldn't find this in your documents."}
        yield {"type": "done", "data": {**m, "standalone_query": q, "grounded": False}}; return
    t = time.time(); top = rerank(q, hits); m["rerank_ms"] = int((time.time() - t) * 1000)
    yield {"type": "sources", "data": top}
    ctx = "\n\n".join(f"[{i+1}] ({h['doc']} p.{h['page']})\n{h['text']}" for i, h in enumerate(top))
    msgs = [{"role": "system", "content": SYSTEM}, *history[-6:],
            {"role": "user", "content": f"Context:\n{ctx}\n\nQuestion: {question}"}]
    t = time.time(); first = None
    stream = llm().chat.completions.create(model=MODEL, messages=msgs, stream=True, temperature=0.2)
    for ev in stream:
        d = ev.choices[0].delta.content if ev.choices else None
        if d:
            if first is None: first = int((time.time() - t) * 1000)
            yield {"type": "token", "data": d}
    m.update(ttft_ms=first, total_ms=int((time.time() - t0) * 1000), standalone_query=q, grounded=True)
    yield {"type": "done", "data": m}
