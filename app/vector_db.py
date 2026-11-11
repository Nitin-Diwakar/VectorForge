"""Unified interface over BruteForce, KD-Tree and HNSW for the 16D demo vectors.

Also the home of the recall@k benchmark: brute force is treated as ground
truth, and HNSW/KD-Tree are scored by how many of the true top-k neighbors
they actually found. This is the number that matters in real systems —
HNSW trades a small amount of recall for a large amount of speed.
"""
import threading
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from app.algorithms.brute_force import BruteForce
from app.algorithms.kdtree import KDTree
from app.algorithms.hnsw import HNSW, HNSWGraphInfo
from app.algorithms.item import VectorItem
from app.distance import get_dist_fn


@dataclass
class Hit:
    id: int
    metadata: str
    category: str
    embedding: List[float]
    distance: float


@dataclass
class SearchOut:
    hits: List[Hit]
    latency_us: int
    algo: str
    metric: str


@dataclass
class BenchOut:
    bruteforce_us: int
    kdtree_us: int
    hnsw_us: int
    kdtree_recall: float
    hnsw_recall: float
    item_count: int
    k: int


class VectorDB:
    def __init__(self, dims: int, m: int = 16, ef_construction: int = 200) -> None:
        self.dims = dims
        self._store: Dict[int, VectorItem] = {}
        self._bf = BruteForce()
        self._kdt = KDTree(dims)
        self._hnsw = HNSW(m, ef_construction)
        self._lock = threading.Lock()
        self._next_id = 1

    def insert(self, metadata: str, category: str, emb: List[float]) -> int:
        dist = get_dist_fn("cosine")
        with self._lock:
            item = VectorItem(self._next_id, metadata, category, emb)
            self._next_id += 1
            self._store[item.id] = item
            self._bf.insert(item)
            self._kdt.insert(item)
            self._hnsw.insert(item, dist)
            return item.id

    def remove(self, item_id: int) -> bool:
        with self._lock:
            if item_id not in self._store:
                return False
            del self._store[item_id]
            self._bf.remove(item_id)
            self._hnsw.remove(item_id)
            self._kdt.rebuild(list(self._store.values()))
            return True

    def search(self, q: List[float], k: int, metric: str, algo: str, ef: int = 50) -> SearchOut:
        import time
        dfn = get_dist_fn(metric)
        with self._lock:
            t0 = time.perf_counter()
            if algo == "bruteforce":
                raw = self._bf.knn(q, k, dfn)
            elif algo == "kdtree":
                raw = self._kdt.knn(q, k, dfn)
            else:
                raw = self._hnsw.knn(q, k, ef, dfn)
            us = int((time.perf_counter() - t0) * 1_000_000)

            hits = [
                Hit(i, self._store[i].metadata, self._store[i].category, self._store[i].emb, d)
                for d, i in raw if i in self._store
            ]
            return SearchOut(hits, us, algo, metric)

    def benchmark(self, q: List[float], k: int, metric: str, ef: int = 50) -> BenchOut:
        import time
        dfn = get_dist_fn(metric)
        with self._lock:
            def timed(fn):
                t = time.perf_counter()
                result = fn()
                return result, int((time.perf_counter() - t) * 1_000_000)

            bf_raw, bf_us = timed(lambda: self._bf.knn(q, k, dfn))
            kd_raw, kd_us = timed(lambda: self._kdt.knn(q, k, dfn))
            hnsw_raw, hnsw_us = timed(lambda: self._hnsw.knn(q, k, ef, dfn))

            ground_truth = {i for _, i in bf_raw}
            kd_recall = self._recall(ground_truth, {i for _, i in kd_raw}, k)
            hnsw_recall = self._recall(ground_truth, {i for _, i in hnsw_raw}, k)

            return BenchOut(bf_us, kd_us, hnsw_us, kd_recall, hnsw_recall, len(self._store), k)

    @staticmethod
    def _recall(ground_truth: set, found: set, k: int) -> float:
        if not ground_truth:
            return 1.0
        denom = min(k, len(ground_truth))
        return round(len(ground_truth & found) / denom, 4)

    def all(self) -> List[VectorItem]:
        with self._lock:
            return list(self._store.values())

    def hnsw_info(self) -> HNSWGraphInfo:
        with self._lock:
            return self._hnsw.get_info()

    def size(self) -> int:
        with self._lock:
            return len(self._store)
