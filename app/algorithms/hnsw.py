"""Hierarchical Navigable Small World graph — the algorithm production vector
databases (Pinecone, Weaviate, Chroma, Milvus) actually use.

Nodes are inserted into a multilayer graph. Each node is randomly assigned a
max layer (fewer nodes survive at higher layers, exponentially). Search starts
at the top layer and greedily descends — the upper layers act as a highway to
the right neighborhood, then layer 0 does the fine-grained search. This gives
O(log N) approximate search instead of O(N) exact brute force.
"""
import heapq
import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from app.distance import DistFn
from app.algorithms.item import VectorItem


@dataclass
class _Node:
    item: VectorItem
    max_layer: int
    neighbors: List[List[int]] = field(default_factory=list)


@dataclass
class HNSWNodeInfo:
    id: int
    metadata: str
    category: str
    max_layer: int


@dataclass
class HNSWEdgeInfo:
    src: int
    dst: int
    layer: int


@dataclass
class HNSWGraphInfo:
    top_layer: int
    node_count: int
    nodes_per_layer: List[int]
    edges_per_layer: List[int]
    nodes: List[HNSWNodeInfo]
    edges: List[HNSWEdgeInfo]


class HNSW:
    def __init__(self, m: int = 16, ef_construction: int = 200, seed: int = 42) -> None:
        self.M = m
        self.M0 = 2 * m
        self.ef_construction = ef_construction
        self.mL = 1.0 / math.log(m)
        self.top_layer = -1
        self.entry_point = -1
        self.graph: Dict[int, _Node] = {}
        self._rng = random.Random(seed)

    # ── helpers ──────────────────────────────────────────────────────
    def _rand_level(self) -> int:
        u = self._rng.random()
        u = max(u, 1e-12)
        return int(math.floor(-math.log(u) * self.mL))

    def _search_layer(self, q: List[float], ep: int, ef: int, layer: int,
                       dist: DistFn) -> List[Tuple[float, int]]:
        visited = {ep}
        d0 = dist(q, self.graph[ep].item.emb)
        # cands: min-heap (closest unexplored candidate first)
        cands: List[Tuple[float, int]] = [(d0, ep)]
        # found: max-heap of the best `ef` results seen so far, stored negated
        found: List[Tuple[float, int]] = [(-d0, ep)]

        while cands:
            cd, cid = heapq.heappop(cands)
            if len(found) >= ef and cd > -found[0][0]:
                break
            node = self.graph.get(cid)
            if node is None or layer >= len(node.neighbors):
                continue
            for nid in node.neighbors[layer]:
                if nid in visited or nid not in self.graph:
                    continue
                visited.add(nid)
                nd = dist(q, self.graph[nid].item.emb)
                if len(found) < ef or nd < -found[0][0]:
                    heapq.heappush(cands, (nd, nid))
                    heapq.heappush(found, (-nd, nid))
                    if len(found) > ef:
                        heapq.heappop(found)

        res = sorted((-d, i) for d, i in found)
        return res

    @staticmethod
    def _select_neighbors(cands: List[Tuple[float, int]], max_m: int) -> List[int]:
        return [i for _, i in cands[:max_m]]

    # ── public API ───────────────────────────────────────────────────
    def insert(self, item: VectorItem, dist: DistFn) -> None:
        node_id = item.id
        lvl = self._rand_level()
        self.graph[node_id] = _Node(item=item, max_layer=lvl, neighbors=[[] for _ in range(lvl + 1)])

        if self.entry_point == -1:
            self.entry_point = node_id
            self.top_layer = lvl
            return

        ep = self.entry_point
        for lc in range(self.top_layer, lvl, -1):
            if lc < len(self.graph[ep].neighbors):
                w = self._search_layer(item.emb, ep, 1, lc, dist)
                if w:
                    ep = w[0][1]

        for lc in range(min(self.top_layer, lvl), -1, -1):
            w = self._search_layer(item.emb, ep, self.ef_construction, lc, dist)
            max_m = self.M0 if lc == 0 else self.M
            sel = self._select_neighbors(w, max_m)
            self.graph[node_id].neighbors[lc] = sel

            for nid in sel:
                nbr = self.graph.get(nid)
                if nbr is None:
                    continue
                if len(nbr.neighbors) <= lc:
                    nbr.neighbors.extend([] for _ in range(lc + 1 - len(nbr.neighbors)))
                conn = nbr.neighbors[lc]
                conn.append(node_id)
                if len(conn) > max_m:
                    ds = sorted(
                        (dist(nbr.item.emb, self.graph[c].item.emb), c)
                        for c in conn if c in self.graph
                    )
                    nbr.neighbors[lc] = [c for _, c in ds[:max_m]]
            if w:
                ep = w[0][1]

        if lvl > self.top_layer:
            self.top_layer = lvl
            self.entry_point = node_id

    def knn(self, q: List[float], k: int, ef: int, dist: DistFn) -> List[Tuple[float, int]]:
        if self.entry_point == -1:
            return []
        ep = self.entry_point
        for lc in range(self.top_layer, 0, -1):
            if lc < len(self.graph[ep].neighbors):
                w = self._search_layer(q, ep, 1, lc, dist)
                if w:
                    ep = w[0][1]
        w = self._search_layer(q, ep, max(ef, k), 0, dist)
        return w[:k]

    def remove(self, item_id: int) -> None:
        if item_id not in self.graph:
            return
        for node in self.graph.values():
            for layer in node.neighbors:
                if item_id in layer:
                    layer.remove(item_id)
        if self.entry_point == item_id:
            self.entry_point = -1
            for nid in self.graph:
                if nid != item_id:
                    self.entry_point = nid
                    break
        del self.graph[item_id]

    def get_info(self) -> HNSWGraphInfo:
        max_l = max(self.top_layer + 1, 1)
        nodes_per_layer = [0] * max_l
        edges_per_layer = [0] * max_l
        nodes: List[HNSWNodeInfo] = []
        edges: List[HNSWEdgeInfo] = []

        for node_id, node in self.graph.items():
            nodes.append(HNSWNodeInfo(node_id, node.item.metadata, node.item.category, node.max_layer))
            for lc in range(min(node.max_layer, max_l - 1) + 1):
                nodes_per_layer[lc] += 1
                if lc < len(node.neighbors):
                    for nid in node.neighbors[lc]:
                        if node_id < nid:
                            edges_per_layer[lc] += 1
                            edges.append(HNSWEdgeInfo(node_id, nid, lc))

        return HNSWGraphInfo(
            top_layer=self.top_layer,
            node_count=len(self.graph),
            nodes_per_layer=nodes_per_layer,
            edges_per_layer=edges_per_layer,
            nodes=nodes,
            edges=edges,
        )

    def size(self) -> int:
        return len(self.graph)
