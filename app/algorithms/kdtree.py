"""Binary space partitioning over axis-aligned splits.

Exact results, O(log N) average case in low dimensions — but degrades toward
brute force as dimensionality grows (the "curse of dimensionality"), which is
exactly why HNSW exists for 768D document embeddings.
"""
import heapq
from typing import List, Optional, Tuple

from app.distance import DistFn
from app.algorithms.item import VectorItem


class _KDNode:
    __slots__ = ("item", "left", "right")

    def __init__(self, item: VectorItem):
        self.item = item
        self.left: Optional["_KDNode"] = None
        self.right: Optional["_KDNode"] = None


class KDTree:
    def __init__(self, dims: int) -> None:
        self.dims = dims
        self.root: Optional[_KDNode] = None

    def insert(self, v: VectorItem) -> None:
        self.root = self._ins(self.root, v, 0)

    def _ins(self, n: Optional[_KDNode], v: VectorItem, d: int) -> _KDNode:
        if n is None:
            return _KDNode(v)
        ax = d % self.dims
        if v.emb[ax] < n.item.emb[ax]:
            n.left = self._ins(n.left, v, d + 1)
        else:
            n.right = self._ins(n.right, v, d + 1)
        return n

    def knn(self, q: List[float], k: int, dist: DistFn) -> List[Tuple[float, int]]:
        # max-heap of size <= k, stored as (-dist, id) so heap[0] is the worst kept match
        heap: List[Tuple[float, int]] = []
        self._knn(self.root, q, k, 0, dist, heap)
        r = sorted((-d, i) for d, i in heap)
        return r

    def _knn(self, n: Optional[_KDNode], q: List[float], k: int, d: int,
              dist: DistFn, heap: List[Tuple[float, int]]) -> None:
        if n is None:
            return
        dn = dist(q, n.item.emb)
        if len(heap) < k or dn < -heap[0][0]:
            heapq.heappush(heap, (-dn, n.item.id))
            if len(heap) > k:
                heapq.heappop(heap)

        ax = d % self.dims
        diff = q[ax] - n.item.emb[ax]
        closer, farther = (n.left, n.right) if diff < 0 else (n.right, n.left)
        self._knn(closer, q, k, d + 1, dist, heap)
        if len(heap) < k or abs(diff) < -heap[0][0]:
            self._knn(farther, q, k, d + 1, dist, heap)

    def rebuild(self, items: List[VectorItem]) -> None:
        self.root = None
        for v in items:
            self.insert(v)
