"""Distance metrics used across BruteForce, KD-Tree and HNSW."""
import math
from typing import Callable, Sequence

DistFn = Callable[[Sequence[float], Sequence[float]], float]


def euclidean(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na < 1e-9 or nb < 1e-9:
        return 1.0
    return 1.0 - dot / (na * nb)


def manhattan(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(abs(x - y) for x, y in zip(a, b))


_METRICS = {"cosine": cosine, "manhattan": manhattan, "euclidean": euclidean}


def get_dist_fn(name: str) -> DistFn:
    return _METRICS.get(name, euclidean)
