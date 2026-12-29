# VectorForge — Build a Vector Database from Scratch in Python
![UI](static/UI.png)

A from-scratch **Vector Database** (Python / FastAPI port of the original C++ project) with a web UI.
Implements **HNSW**, **KD-Tree**, and **Brute Force** search side-by-side, with a **recall@k benchmark**
(not just speed) so you can see the real accuracy/speed trade-off HNSW makes — plus a **RAG pipeline**
using **Ollama** for local embeddings and **Groq** for LLM generation.

> Educational project: shows how production vector databases (Pinecone, Weaviate, Chroma) work under the hood.

---

## What's different from the C++ version

| Area | C++ original | VectorForge (Python) |
|---|---|---|
| Algorithms | HNSW / KD-Tree / Brute Force in C++ | Same algorithms, ported line-for-line to Python |
| Request parsing | Hand-rolled string search (fragile) | Pydantic models (validated, type-safe) |
| Benchmark | Speed only | **Speed + recall@k** (HNSW/KD-Tree scored against brute-force ground truth) |
| Embeddings | Ollama (`nomic-embed-text`) | Same — Ollama (`nomic-embed-text`) |
| LLM generation | Ollama (`llama3.2`) | **Groq API** (placeholder — add your key) |

---

## Setup

### 1. Install Python dependencies

```bash
cd "VectorForge"
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Install Ollama (for embeddings only)

Download from [ollama.com](https://ollama.com), then:

```bash
ollama pull nomic-embed-text
```

### 3. Configure Groq (for RAG answers)

```bash
copy .env.example .env
```

Edit `.env` and set:

```
GROQ_API_KEY=your_key_here
GROQ_MODEL=qwen/qwen3.8-27b
```

Get a key at https://console.groq.com/keys. Until this is set, demo search / HNSW / KD-Tree / benchmark
all work fully — only the **Ask AI** tab's answer generation needs the key (retrieval via Ollama still works
and will show you which chunks were retrieved).

### 4. Run

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8080 --reload
```

Open **http://localhost:8080**.

---

## Project Structure

```
VectorForge/
├── app/
│   ├── algorithms/
│   │   ├── brute_force.py   ← O(N·d) exact baseline
│   │   ├── kdtree.py        ← O(log N) exact, axis-aligned partitioning
│   │   ├── hnsw.py          ← O(log N) approximate, multilayer graph
│   │   └── item.py
│   ├── clients/
│   │   ├── ollama_client.py ← embeddings (nomic-embed-text)
│   │   └── groq_client.py   ← LLM generation (placeholder, needs GROQ_API_KEY)
│   ├── vector_db.py         ← unifies all 3 algos + recall@k benchmark (16D demo vectors)
│   ├── document_db.py       ← HNSW-only index for real embeddings (RAG)
│   ├── chunker.py           ← overlapping word-chunking for long documents
│   ├── demo_data.py         ← 20 demo vectors across CS/Math/Food/Sports
│   ├── config.py
│   └── main.py              ← FastAPI app + all REST routes
├── static/
│   └── index.html           ← frontend (PCA scatter plot, chat UI, benchmark)
├── requirements.txt
└── .env.example
```

---

## REST API Reference

### Demo Vector Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/search?v=f1,f2,...&k=5&metric=cosine&algo=hnsw&ef=50` | K-NN search |
| `POST` | `/insert` | Insert a demo vector |
| `DELETE` | `/delete/{id}` | Delete by ID |
| `GET` | `/items` | List all demo vectors |
| `GET` | `/benchmark?v=...&k=5&metric=cosine&ef=50` | Speed **and recall@k** for all 3 algorithms |
| `GET` | `/hnsw-info` | HNSW graph structure and layer stats |
| `GET` | `/stats` | Database statistics |

### Document & RAG Endpoints

| Method | Endpoint | Body | Description |
|---|---|---|---|
| `POST` | `/doc/insert` | `{"title":"...","text":"..."}` | Chunk, embed (Ollama), store |
| `GET` | `/doc/list` | — | List all stored documents |
| `DELETE` | `/doc/delete/{id}` | — | Delete document chunk |
| `POST` | `/doc/ask` | `{"question":"...","k":3}` | RAG: retrieve (Ollama) + generate (Groq) |
| `GET` | `/status` | — | Ollama + Groq status, model info |

---

## Why recall@k matters

The benchmark panel now reports, alongside latency, what fraction of the *true* nearest neighbors
(found by exhaustive brute force) each index actually returned:

- **KD-Tree** is exact in low dimensions, so recall should stay at/near 100% for the 16D demo vectors.
- **HNSW** is *approximate* — it trades a small amount of recall for large speedups, especially as the
  dataset grows. Insert more vectors and re-run the benchmark to watch this trade-off play out.

---

## License

MIT — use this however you want.
