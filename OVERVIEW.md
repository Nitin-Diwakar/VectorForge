# VectorForge

**A vector database, built from scratch, so you can see how semantic search actually works.**

## What it is

VectorForge is an educational implementation of a vector database — the kind of system that powers semantic search and RAG (Retrieval-Augmented Generation) in modern AI apps like ChatGPT plugins, Notion AI, or customer-support bots. Instead of calling a managed service like Pinecone or a library like FAISS, every search algorithm here is written from first principles, with a web UI to watch it work in real time.

## What it does

1. **Stores and searches vectors.** A vector is just a list of numbers representing the "meaning" of a piece of text. VectorForge indexes vectors and finds the ones most similar to a query.
2. **Compares three search algorithms side-by-side** — on both speed *and* accuracy — so the tradeoffs are visible instead of theoretical.
3. **Runs a full RAG pipeline**: paste a document → it's chunked and embedded → ask a question → the most relevant chunks are retrieved → an LLM generates an answer grounded in that context.
4. **Visualizes it all live**: a 2D projection of the vector space, the internal graph structure of the index, and latency/accuracy numbers update as you interact.

## Key features

| Feature | Why it matters |
|---|---|
| **Brute Force, KD-Tree, and HNSW** search, implemented from scratch | Shows the progression from "obviously correct but slow" to "the actual algorithm production vector DBs use" |
| **Speed *and* recall@k benchmarking** | Most demos only show speed. This shows that HNSW is *approximate* — it trades a small amount of accuracy for a large speedup, which is the central tradeoff in real-world vector search |
| **Three distance metrics** (cosine, Euclidean, Manhattan) | Different metrics suit different data; the UI lets you swap them and see results change |
| **Real embeddings via Ollama** (`nomic-embed-text`, 768D) | Documents aren't toy vectors — they're genuine embeddings from a local model |
| **RAG answers via Groq** (Qwen model) | Retrieved context is handed to an actual LLM to produce a grounded, natural-language answer |
| **Live 2D scatter plot + HNSW graph view** | Makes an abstract data structure (a multilayer navigable graph) visually intuitive |

## How it's built

| Piece | Role |
|---|---|
| `app/algorithms/` | The three search algorithms (brute force, KD-tree, HNSW), implemented with no external search library |
| `app/vector_db.py` | Combines all three for the demo vectors; runs the benchmark and scores recall@k against brute-force ground truth |
| `app/document_db.py` | HNSW-only index over real document embeddings, used by the RAG pipeline |
| `app/chunker.py` | Splits long documents into overlapping chunks before embedding |
| `app/clients/` | Two small HTTP clients — one for Ollama (embeddings), one for Groq (LLM generation) |
| `app/main.py` | FastAPI REST API wiring everything together |
| `static/index.html` | Frontend: search UI, scatter plot, HNSW graph stats, RAG chat |

## Why this is interesting

Anyone can call a vector database's API. Building one reveals the actual engineering problem: exact search (brute force, KD-tree) gets exponentially harder as dimensions grow, which is why production systems use approximate graph-based methods like HNSW — accepting a small accuracy cost for a massive speed gain. VectorForge makes that tradeoff something you can measure and watch happen, rather than take on faith.

## Try it

```bash
uvicorn app.main:app --port 8080 --reload
```

Open `http://localhost:8080` — search the demo vectors, run the benchmark, or upload a document and ask it a question.
