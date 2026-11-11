"""HNSW-backed store for real Ollama embeddings (768D), used by the RAG pipeline."""
import threading
from dataclasses import dataclass
from typing import Dict, List, Tuple

from app.algorithms.brute_force import BruteForce
from app.algorithms.hnsw import HNSW
from app.algorithms.item import VectorItem
from app.distance import cosine


@dataclass
class DocItem:
    id: int
    title: str
    text: str
    emb: List[float]


class DocumentDB:
    def __init__(self) -> None:
        self._store: Dict[int, DocItem] = {}
        self._hnsw = HNSW(16, 200)
        self._bf = BruteForce()
        self._lock = threading.Lock()
        self._next_id = 1
        self._dims = 0

    def insert(self, title: str, text: str, emb: List[float]) -> int:
        with self._lock:
            if self._dims == 0:
                self._dims = len(emb)
            item = DocItem(self._next_id, title, text, emb)
            self._next_id += 1
            self._store[item.id] = item
            vi = VectorItem(item.id, title, "doc", emb)
            self._hnsw.insert(vi, cosine)
            self._bf.insert(vi)
            return item.id

    def search(self, q: List[float], k: int, max_dist: float = 0.7) -> List[Tuple[float, DocItem]]:
        with self._lock:
            if not self._store:
                return []
            raw = self._bf.knn(q, k, cosine) if len(self._store) < 10 else self._hnsw.knn(q, k, 50, cosine)
            out = []
            for d, i in raw:
                if i in self._store and d <= max_dist:
                    out.append((d, self._store[i]))
            return out

    def remove(self, item_id: int) -> bool:
        with self._lock:
            if item_id not in self._store:
                return False
            del self._store[item_id]
            self._hnsw.remove(item_id)
            self._bf.remove(item_id)
            return True

    def all(self) -> List[DocItem]:
        with self._lock:
            return list(self._store.values())

    def size(self) -> int:
        with self._lock:
            return len(self._store)

    def dims(self) -> int:
        return self._dims
