from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from app import config
from app.vector_db import VectorDB
from app.document_db import DocumentDB
from app.demo_data import load_demo
from app.chunker import chunk_text
from app.clients.ollama_client import OllamaClient
from app.clients.groq_client import GroqClient

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"

app = FastAPI(title="VectorForge")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

db = VectorDB(config.DEMO_DIMS)
doc_db = DocumentDB()
ollama = OllamaClient()
groq = GroqClient()


@app.on_event("startup")
def startup() -> None:
    load_demo(db)
    ollama_up = ollama.is_available()
    groq_ready = groq.is_configured()
    print("=== VectorForge Engine ===")
    print("http://localhost:8080")
    print(f"{db.size()} demo vectors | {config.DEMO_DIMS} dims | HNSW+KD-Tree+BruteForce")
    print(f"Ollama (embeddings): {'ONLINE' if ollama_up else 'OFFLINE (install from ollama.com)'}")
    if ollama_up:
        print(f"  embed model: {ollama.embed_model}")
    print(f"Groq (LLM):          {'CONFIGURED — ' + groq.model if groq_ready else 'NOT CONFIGURED (set GROQ_API_KEY in .env)'}")


# ── request bodies ──────────────────────────────────────────────────

class InsertVectorBody(BaseModel):
    metadata: str
    category: str = "cs"
    embedding: List[float]


class DocInsertBody(BaseModel):
    title: str
    text: str


class DocQuestionBody(BaseModel):
    question: str
    k: int = 3


# ── demo vector endpoints ───────────────────────────────────────────

@app.get("/search")
def search(v: str, k: int = 5, metric: str = "cosine", algo: str = "hnsw", ef: int = 50):
    try:
        q = [float(x) for x in v.split(",") if x.strip() != ""]
    except ValueError:
        return JSONResponse({"error": "invalid vector"}, status_code=400)
    if len(q) != config.DEMO_DIMS:
        return JSONResponse({"error": f"need {config.DEMO_DIMS}D vector"}, status_code=400)

    out = db.search(q, k, metric, algo, ef)
    return {
        "results": [
            {"id": h.id, "metadata": h.metadata, "category": h.category,
             "distance": h.distance, "embedding": h.embedding}
            for h in out.hits
        ],
        "latencyUs": out.latency_us,
        "algo": out.algo,
        "metric": out.metric,
    }


@app.post("/insert")
def insert(body: InsertVectorBody):
    if len(body.embedding) != config.DEMO_DIMS:
        return JSONResponse({"error": f"need {config.DEMO_DIMS}D vector"}, status_code=400)
    item_id = db.insert(body.metadata, body.category, body.embedding)
    return {"id": item_id}


@app.delete("/delete/{item_id}")
def delete(item_id: int):
    return {"ok": db.remove(item_id)}


@app.get("/items")
def items():
    return [
        {"id": v.id, "metadata": v.metadata, "category": v.category, "embedding": v.emb}
        for v in db.all()
    ]


@app.get("/benchmark")
def benchmark(v: str, k: int = 5, metric: str = "cosine", ef: int = 50):
    try:
        q = [float(x) for x in v.split(",") if x.strip() != ""]
    except ValueError:
        return JSONResponse({"error": "invalid vector"}, status_code=400)
    if len(q) != config.DEMO_DIMS:
        return JSONResponse({"error": f"need {config.DEMO_DIMS}D vector"}, status_code=400)

    b = db.benchmark(q, k, metric, ef)
    return {
        "bruteforceUs": b.bruteforce_us,
        "kdtreeUs": b.kdtree_us,
        "hnswUs": b.hnsw_us,
        "kdtreeRecall": b.kdtree_recall,
        "hnswRecall": b.hnsw_recall,
        "itemCount": b.item_count,
        "k": b.k,
    }


@app.get("/hnsw-info")
def hnsw_info():
    gi = db.hnsw_info()
    return {
        "topLayer": gi.top_layer,
        "nodeCount": gi.node_count,
        "nodesPerLayer": gi.nodes_per_layer,
        "edgesPerLayer": gi.edges_per_layer,
        "nodes": [{"id": n.id, "metadata": n.metadata, "category": n.category, "maxLyr": n.max_layer}
                  for n in gi.nodes],
        "edges": [{"src": e.src, "dst": e.dst, "lyr": e.layer} for e in gi.edges],
    }


# ── document + RAG endpoints ────────────────────────────────────────

@app.post("/doc/insert")
def doc_insert(body: DocInsertBody):
    if not body.title.strip() or not body.text.strip():
        return JSONResponse({"error": "need title and text"}, status_code=400)

    chunks = chunk_text(body.text, 250, 30)
    ids = []
    for i, chunk in enumerate(chunks):
        emb = ollama.embed(chunk)
        if emb is None:
            return JSONResponse({
                "error": "Ollama unavailable. Install from https://ollama.com then run: "
                         "ollama pull nomic-embed-text"
            }, status_code=503)
        title = f"{body.title} [{i + 1}/{len(chunks)}]" if len(chunks) > 1 else body.title
        ids.append(doc_db.insert(title, chunk, emb))

    return {"ids": ids, "chunks": len(chunks), "dims": doc_db.dims()}


@app.delete("/doc/delete/{item_id}")
def doc_delete(item_id: int):
    return {"ok": doc_db.remove(item_id)}


@app.get("/doc/list")
def doc_list():
    docs = doc_db.all()
    out = []
    for d in docs:
        preview = d.text[:120] + ("…" if len(d.text) > 120 else "")
        out.append({"id": d.id, "title": d.title, "preview": preview, "words": len(d.text.split())})
    return out


@app.post("/doc/search")
def doc_search(body: DocQuestionBody):
    if not body.question.strip():
        return JSONResponse({"error": "need question"}, status_code=400)
    q_emb = ollama.embed(body.question)
    if q_emb is None:
        return JSONResponse({"error": "Ollama unavailable"}, status_code=503)

    hits = doc_db.search(q_emb, body.k)
    return {"contexts": [{"id": d.id, "title": d.title, "distance": dist} for dist, d in hits]}


@app.post("/doc/ask")
def doc_ask(body: DocQuestionBody):
    if not body.question.strip():
        return JSONResponse({"error": "need question"}, status_code=400)

    q_emb = ollama.embed(body.question)
    if q_emb is None:
        return JSONResponse({"error": "Ollama unavailable"}, status_code=503)

    hits = doc_db.search(q_emb, body.k)

    ctx_parts = [f"[{i + 1}] {d.title}:\n{d.text}\n" for i, (_, d) in enumerate(hits)]
    prompt = (
        "You are a helpful assistant. Answer the user's question directly. "
        "Use the provided context if it contains relevant information. "
        "If it doesn't, just use your own general knowledge. "
        "IMPORTANT: Do NOT mention the 'context', 'provided text', or say things like "
        "'the context doesn't mention'. Just answer the question naturally.\n\n"
        f"Context:\n{''.join(ctx_parts)}\n"
        f"Question: {body.question}\n\n"
        "Answer:"
    )

    answer = groq.generate(prompt)

    return {
        "answer": answer,
        "model": groq.model,
        "contexts": [
            {"id": d.id, "title": d.title, "text": d.text, "distance": dist}
            for dist, d in hits
        ],
        "docCount": doc_db.size(),
    }


# ── status / stats ───────────────────────────────────────────────────

@app.get("/status")
def status():
    return {
        "ollamaAvailable": ollama.is_available(),
        "embedModel": ollama.embed_model,
        "groqConfigured": groq.is_configured(),
        "groqModel": groq.model,
        "docCount": doc_db.size(),
        "docDims": doc_db.dims(),
        "demoDims": config.DEMO_DIMS,
        "demoCount": db.size(),
    }


@app.get("/stats")
def stats():
    return {
        "count": db.size(),
        "dims": config.DEMO_DIMS,
        "algorithms": ["bruteforce", "kdtree", "hnsw"],
        "metrics": ["euclidean", "cosine", "manhattan"],
    }


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")
