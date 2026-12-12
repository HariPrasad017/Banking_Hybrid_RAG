"""FAISS cosine-similarity index."""
from __future__ import annotations

from pathlib import Path

import faiss
import numpy as np


class VectorIndex:
    def __init__(self, index=None):
        self.index = index

    @property
    def size(self) -> int:
        return 0 if self.index is None else self.index.ntotal

    def build(self, vectors: np.ndarray) -> None:
        if len(vectors) == 0:
            self.index = None
            return
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(np.ascontiguousarray(vectors, dtype="float32"))

    def search(self, query_vector: np.ndarray, top_k: int) -> list[tuple[int, float]]:
        """Return (position, cosine similarity), best first."""
        if self.size == 0 or top_k <= 0:
            return []
        query = np.ascontiguousarray(query_vector, dtype="float32").reshape(1, -1)
        scores, positions = self.index.search(query, min(top_k, self.size))
        return [(int(p), float(s)) for p, s in zip(positions[0], scores[0]) if p >= 0]

    def vector_at(self, position: int) -> np.ndarray:
        return self.index.reconstruct(position)

    # Python does the file I/O because faiss.write_index can fail on Windows
    # when the folder path has non-English characters.
    def to_bytes(self) -> bytes:
        return b"" if self.index is None else faiss.serialize_index(self.index).tobytes()

    @classmethod
    def load(cls, path: Path) -> "VectorIndex":
        data = Path(path).read_bytes()
        if not data:
            return cls()
        return cls(faiss.deserialize_index(np.frombuffer(data, dtype="uint8")))
