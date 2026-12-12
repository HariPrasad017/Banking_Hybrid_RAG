"""Ingestion, persistence and searching. The UI talks only to this class."""
from __future__ import annotations

import hashlib
import json
import os
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.document_loader import DocumentError, load_document
from src.embeddings import get_embedder
from src.hybrid_search import reciprocal_rank_fusion
from src.keyword_search import KeywordIndex
from src.text_chunker import split_text
from src.vector_search import VectorIndex
from utils.config import (CANDIDATE_K, CATEGORY_KEYWORDS, CHUNK_OVERLAP, CHUNK_SIZE,
                          DEFAULT_CATEGORY, SAMPLE_DIR, SUPPORTED_EXTENSIONS, TOP_K,
                          VECTOR_STORE_DIR)


@dataclass
class IngestResult:
    name: str
    status: str  # "added", "updated", "duplicate" or "error"
    message: str
    chunks: int = 0


def _hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _title(name: str) -> str:
    return Path(name).stem.replace("_", " ").replace("-", " ")


def guess_category(name: str, text: str) -> str:
    """The file name decides first; otherwise the most frequent phrases win."""
    title, body = _title(name).lower(), text.lower()
    for category, phrases in CATEGORY_KEYWORDS.items():
        if any(p in title for p in phrases):
            return category
    counts = {c: sum(body.count(p) for p in phrases)
              for c, phrases in CATEGORY_KEYWORDS.items()}
    best = max(counts, key=counts.get)
    return best if counts[best] else DEFAULT_CATEGORY


def _search_text(chunk: dict) -> str:
    """Text that gets indexed: the document title gives each chunk context."""
    return f"{_title(chunk['document'])}. {chunk['text']}"


class DocumentManager:
    def __init__(self, store_dir: Path | str = VECTOR_STORE_DIR, embedder=None):
        self.store_dir = Path(store_dir)
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.store_dir / "faiss.index"
        self.meta_path = self.store_dir / "metadata.json"
        self.embedder = embedder or get_embedder()
        self.lock = threading.RLock()
        self.documents: dict[str, dict] = {}
        self.chunks: list[dict] = []  # position in this list == position in FAISS
        self.vectors = VectorIndex()
        self.keywords = KeywordIndex()
        self.warning = ""
        self._load()

    # ---------- persistence ----------
    def _settings(self) -> dict:
        return {"model": self.embedder.model_name,
                "chunk_size": CHUNK_SIZE, "chunk_overlap": CHUNK_OVERLAP}

    def _load(self) -> None:
        if not self.meta_path.exists():
            return
        try:
            meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
            documents, saved_settings = meta["documents"], meta["settings"]
            chunks = self._unique_chunks(documents)
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            self.warning = ("Saved metadata was unreadable, so the index was reset. "
                            "Please upload your documents again.")
            return

        self.documents = documents
        try:
            if saved_settings != self._settings():
                raise ValueError("settings changed")
            if _hash(self.index_path.read_bytes()) != meta["index_hash"]:
                raise ValueError("index and metadata do not match")
            vectors = VectorIndex.load(self.index_path)
            if vectors.size != len(chunks):
                raise ValueError("wrong number of vectors")
            self.chunks, self.vectors = chunks, vectors
            self.keywords = KeywordIndex([_search_text(c) for c in chunks])
        except Exception:
            # The text is still in metadata.json, so the index can be rebuilt.
            self._commit(documents)

    @staticmethod
    def _unique_chunks(documents: dict) -> list[dict]:
        """All chunks across documents, with identical text indexed only once."""
        unique: dict[str, dict] = {}
        for name, info in documents.items():
            for chunk in info["chunks"]:
                unique.setdefault(chunk["id"], {**chunk, "document": name,
                                                "category": info["category"]})
        return list(unique.values())

    def _commit(self, documents: dict) -> None:
        """Rebuild both indexes for `documents`, save, then switch over."""
        chunks = self._unique_chunks(documents)
        # Reuse vectors already computed for unchanged chunks.
        known = {}
        if self.vectors.size == len(self.chunks):
            known = {(c["id"], c["document"]): self.vectors.vector_at(i)
                     for i, c in enumerate(self.chunks)}
        missing = [c for c in chunks if (c["id"], c["document"]) not in known]
        if missing:
            new_vectors = self.embedder.encode([_search_text(c) for c in missing])
            known.update({(c["id"], c["document"]): v
                          for c, v in zip(missing, new_vectors)})

        vectors = VectorIndex()
        if chunks:
            vectors.build(np.vstack([known[(c["id"], c["document"])] for c in chunks]))

        data = vectors.to_bytes()
        meta = {"settings": self._settings(), "index_hash": _hash(data),
                "documents": documents}
        self._write(self.index_path, data)
        self._write(self.meta_path,
                    json.dumps(meta, ensure_ascii=False, indent=1).encode("utf-8"))

        self.documents, self.chunks, self.vectors = documents, chunks, vectors
        self.keywords = KeywordIndex([_search_text(c) for c in chunks])

    @staticmethod
    def _write(path: Path, data: bytes) -> None:
        temp = path.with_name(path.name + ".tmp")
        temp.write_bytes(data)
        os.replace(temp, path)

    # ---------- ingestion ----------
    def add_document(self, name: str, data: bytes, source: str = "upload") -> IngestResult:
        name = Path(name).name
        with self.lock:
            file_hash = _hash(data)
            for existing, info in self.documents.items():
                if info["file_hash"] == file_hash:
                    return IngestResult(name, "duplicate",
                                        f"{name}: already indexed as {existing}.")
            try:
                pages = load_document(name, data)
                chunks = [{"id": _hash(" ".join(text.lower().split()).encode("utf-8")),
                           "page": page.page_number, "text": text}
                          for page in pages for text in split_text(page.text)]
                if not chunks:
                    raise DocumentError(f"{name}: no text to index.")
                status = "updated" if name in self.documents else "added"
                info = {"file_hash": file_hash, "source": source, "chunks": chunks,
                        "category": guess_category(name, " ".join(p.text for p in pages))}
                before = len(self.chunks) - self._owned_count(name)
                self._commit({**self.documents, name: info})
            except DocumentError as exc:
                return IngestResult(name, "error", str(exc))
            except Exception as exc:
                return IngestResult(name, "error", f"{name}: indexing failed ({exc}).")
            added = max(len(self.chunks) - before, 0)
            return IngestResult(name, status, f"{name}: {status}, {added} chunks indexed.",
                                added)

    def _owned_count(self, name: str) -> int:
        return sum(1 for c in self.chunks if c["document"] == name)

    def load_samples(self, sample_dir: Path | str = SAMPLE_DIR) -> list[IngestResult]:
        """Index sample files that are new or changed. Never overwrites uploads."""
        results = []
        sample_dir = Path(sample_dir)
        if not sample_dir.is_dir():
            return [IngestResult(str(sample_dir), "error", "Sample folder is missing.")]
        for path in sorted(sample_dir.iterdir()):
            if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue
            existing = self.documents.get(path.name)
            data = path.read_bytes()
            if existing and (existing["source"] != "sample"
                             or existing["file_hash"] == _hash(data)):
                continue
            results.append(self.add_document(path.name, data, source="sample"))
        return results

    def reset_to_samples(self) -> None:
        with self.lock:
            self._commit({})
            self.load_samples()

    # ---------- statistics ----------
    @property
    def document_count(self) -> int:
        return len(self.documents)

    @property
    def chunk_count(self) -> int:
        return len(self.chunks)

    @property
    def categories(self) -> list[str]:
        return sorted({info["category"] for info in self.documents.values()})

    # ---------- search ----------
    def _results(self, matches: list[tuple[int, float]]) -> list[dict]:
        return [{**self.chunks[i], "score": score, "rank": rank}
                for rank, (i, score) in enumerate(matches, start=1)]

    def vector_search(self, query: str, top_k: int = TOP_K) -> list[dict]:
        if not query.strip():
            return []
        with self.lock:
            if not self.chunks:
                return []
            return self._results(
                self.vectors.search(self.embedder.encode([query.strip()])[0], top_k))

    def keyword_search(self, query: str, top_k: int = TOP_K) -> list[dict]:
        with self.lock:
            return self._results(self.keywords.search(query, top_k))

    def hybrid_search(self, query: str, top_k: int = TOP_K) -> list[dict]:
        if not query.strip():
            return []
        with self.lock:
            lists = {"vector": self.vector_search(query, CANDIDATE_K),
                     "keyword": self.keyword_search(query, CANDIDATE_K)}
            by_id = {r["id"]: r for results in lists.values() for r in results}
            fused = reciprocal_rank_fusion(
                {name: [r["id"] for r in results] for name, results in lists.items()},
                top_k=top_k)
            return [{**by_id[f["id"]], "score": f["score"], "rank": rank,
                     "vector_rank": f["ranks"].get("vector"),
                     "keyword_rank": f["ranks"].get("keyword")}
                    for rank, f in enumerate(fused, start=1)]
