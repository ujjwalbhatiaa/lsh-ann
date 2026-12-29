"""Random-projection LSH index for approximate nearest-neighbour search.

Pure Python, no dependencies. Vectors are dicts of {dimension: weight} or plain
lists of floats. Similarity is cosine, which is what random hyperplane LSH
approximates: two vectors land on the same side of a random hyperplane with
probability 1 - theta/pi, so hashing on ``bands`` independent hyperplanes and
bucketing on ``rows``-sized keys gives a tunable recall/speed trade-off.

The index is built for read-heavy workloads: build once, then query many times.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Iterable, Sequence


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _norm(v: Sequence[float]) -> float:
    return math.sqrt(sum(x * x for x in v))


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    na, nb = _norm(a), _norm(b)
    if na == 0.0 or nb == 0.0:
        return 0.0
    return _dot(a, b) / (na * nb)


@dataclass
class LSHIndex:
    """Multi-table random-projection LSH index.

    ``dim`` is the vector dimension, ``tables`` the number of independent hash
    tables, ``rows`` how many hyperplanes each table hashes on, and ``seed``
    makes the hyperplanes reproducible.
    """

    dim: int
    tables: int = 8
    rows: int = 4
    seed: int = 0
    _planes: list[list[list[float]]] = field(default_factory=list, repr=False)
    _buckets: list[dict[tuple[int, ...], list[int]]] = field(default_factory=list, repr=False)
    _vectors: list[list[float]] = field(default_factory=list, repr=False)
    _ids: list[str] = field(default_factory=list, repr=False)

    def __post_init__(self) -> None:
        rng = random.Random(self.seed)
        # gaussian hyperplanes are the standard choice for cosine LSH
        self._planes = [
            [[rng.gauss(0.0, 1.0) for _ in range(self.dim)] for _ in range(self.rows)]
            for _ in range(self.tables)
        ]
        self._buckets = [{} for _ in range(self.tables)]

    # ------------------------------------------------------------------ building
    def _keys(self, vector: Sequence[float]) -> list[tuple[int, ...]]:
        keys = []
        for table in self._planes:
            keys.append(tuple(1 if _dot(plane, vector) >= 0 else 0 for plane in table))
        return keys

    def add(self, item_id: str, vector: Sequence[float]) -> None:
        if len(vector) != self.dim:
            raise ValueError(f"expected {self.dim}-dimensional vector, got {len(vector)}")
        index = len(self._vectors)
        self._vectors.append(list(vector))
        self._ids.append(item_id)
        for table_index, key in enumerate(self._keys(vector)):
            self._buckets[table_index].setdefault(key, []).append(index)

    def add_many(self, items: Iterable[tuple[str, Sequence[float]]]) -> None:
        for item_id, vector in items:
            self.add(item_id, vector)

    def __len__(self) -> int:
        return len(self._vectors)

    # ------------------------------------------------------------------ querying
    def query(self, vector: Sequence[float], k: int = 10) -> list[tuple[str, float]]:
        """Return up to ``k`` (id, cosine) pairs, best first."""
        if not self._vectors:
            return []
        candidates: set[int] = set()
        for table_index, key in enumerate(self._keys(vector)):
            candidates.update(self._buckets[table_index].get(key, ()))
        if not candidates:  # empty buckets: fall back to a full scan, never wrong
            candidates = set(range(len(self._vectors)))
        scored = [(self._ids[i], cosine(vector, self._vectors[i])) for i in candidates]
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:k]

    def recall(self, queries: Iterable[Sequence[float]], k: int = 10) -> float:
        """Mean recall@k of the index against an exact cosine search."""
        total = 0.0
        count = 0
        for vector in queries:
            exact = self.brute_force(vector, k)
            approximate = {item for item, _ in self.query(vector, k)}
            total += len(approximate & {item for item, _ in exact}) / max(1, len(exact))
            count += 1
        return total / count if count else 0.0

    def brute_force(self, vector: Sequence[float], k: int = 10) -> list[tuple[str, float]]:
        scored = [(self._ids[i], cosine(vector, self._vectors[i])) for i in range(len(self._vectors))]
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:k]
