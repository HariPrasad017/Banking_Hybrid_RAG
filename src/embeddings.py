"""Text embeddings with sentence-transformers (CPU, cached on disk)."""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from utils.config import MODEL_CACHE_DIR, MODEL_NAME


class Embedder:
    def __init__(self, model_name: str = MODEL_NAME):
        self.model_name = model_name
        self._model = None

    @property
    def model(self):
        """Load on first use; download only if not already cached in models/."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            options = {"cache_folder": str(MODEL_CACHE_DIR), "device": "cpu"}
            try:
                self._model = SentenceTransformer(
                    self.model_name, local_files_only=True, **options)
            except Exception:
                try:
                    self._model = SentenceTransformer(self.model_name, **options)
                except Exception as exc:
                    raise RuntimeError(
                        "Could not load the embedding model. The first run needs an "
                        f"internet connection to download it. Details: {exc}") from exc
        return self._model

    def encode(self, texts: list[str]) -> np.ndarray:
        """Unit-length float32 vectors, so inner product = cosine similarity."""
        vectors = self.model.encode(
            texts, batch_size=32, normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=False)
        return np.asarray(vectors, dtype="float32")


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    return Embedder()
