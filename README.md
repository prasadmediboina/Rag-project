# DocuMind – Advanced Full-Stack RAG

Production-style Retrieval-Augmented Generation app: upload PDFs/TXT/MD and chat with grounded, cited answers.

## Architecture
```
Upload → pypdf → sentence-aware chunking (overlap) → bge-small ONNX embeddings → persisted index
Query → conversational rewrite → Dense (cosine) + BM25 → Reciprocal Rank Fusion
      → LLM listwise rerank → grounded prompt → streamed answer (SSE) with [n] citations
```

## Features
- **Hybrid retrieval** (semantic + keyword) fused with RRF
- **LLM reranking** with safe fallback to RRF order
- **Conversational query rewriting** for follow-up questions
- **Hallucination guardrail**: similarity floor → "not found in documents"
- **Token streaming (SSE)**, inline citations, per-request latency metrics (retrieve / rerank / TTFT)
- Rate limiting, upload validation, health check, Dockerized, pytest
- Provider-agnostic (any OpenAI-compatible API: Groq, OpenAI, OpenRouter)

## Run locally
```
pip install -r requirements.txt
cp .env.example .env   # add key, then: export $(cat .env | xargs)
uvicorn app.main:app --reload
pytest
```

## Deploy on Render
Push to GitHub → Render → New → Blueprint → select repo → set `LLM_API_KEY` → deploy.
Note: free tier disk is ephemeral, so the index resets on redeploy (use Qdrant/pgvector for persistence).

## Resume bullets
- Built a full-stack hybrid RAG system (BM25 + dense embeddings, RRF fusion, LLM reranking) with streamed, cited answers via FastAPI/SSE; deployed with Docker on Render.
- Reduced hallucinations with a similarity-threshold guardrail and conversational query rewriting; exposed per-stage latency metrics (retrieve/rerank/TTFT).
