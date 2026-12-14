import io, json, time, collections
from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.responses import StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from pypdf import PdfReader
from . import rag

app = FastAPI(title="DocuMind – Advanced RAG")
hits_log = collections.defaultdict(list)

def limit(req: Request, n=30, per=60):
    ip = req.client.host; now = time.time()
    hits_log[ip] = [t for t in hits_log[ip] if now - t < per]
    if len(hits_log[ip]) >= n: raise HTTPException(429, "Rate limit exceeded")
    hits_log[ip].append(now)

class Msg(BaseModel): role: str; content: str
class ChatReq(BaseModel): question: str; history: list[Msg] = []

@app.get("/api/health")
def health(): return {"ok": True, "chunks": len(rag.store.chunks), "docs": len(rag.store.docs())}

@app.get("/api/docs")
def docs(): return rag.store.docs()

@app.post("/api/upload")
async def upload(req: Request, file: UploadFile = File(...)):
    limit(req, 10)
    raw = await file.read()
    if len(raw) > 10_000_000: raise HTTPException(413, "Max 10MB")
    name = file.filename or "doc"
    if name.lower().endswith(".pdf"):
        pages = [(i + 1, p.extract_text() or "") for i, p in enumerate(PdfReader(io.BytesIO(raw)).pages)]
    elif name.lower().endswith((".txt", ".md")):
        pages = [(1, raw.decode("utf-8", "ignore"))]
    else: raise HTTPException(400, "Use PDF, TXT or MD")
    try: doc_id, n = rag.store.add(name, pages)
    except ValueError as e: raise HTTPException(422, str(e))
    return {"id": doc_id, "name": name, "chunks": n}

@app.delete("/api/docs/{doc_id}")
def delete(doc_id: str): rag.store.remove(doc_id); return {"ok": True}

@app.post("/api/chat")
def chat(body: ChatReq, req: Request):
    limit(req)
    hist = [m.model_dump() for m in body.history]
    def gen():
        try:
            for ev in rag.answer_stream(body.question, hist):
                yield f"data: {json.dumps(ev)}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'data': str(e)})}\n\n"
    return StreamingResponse(gen(), media_type="text/event-stream")

app.mount("/static", StaticFiles(directory="app/static"), name="static")
@app.get("/")
def index(): return FileResponse("app/static/index.html")
