"""Tests. Run from the project folder:  python -m unittest -v

Pipeline tests use a tiny stand-in encoder, so they run fast and offline.
RealModelTests use all-MiniLM-L6-v2 and are skipped if it cannot be loaded.
"""
from __future__ import annotations

import io
import tempfile
import unittest
import zlib
from pathlib import Path

import numpy as np
from pypdf import PdfWriter

from src.document_loader import DocumentError, load_document, load_path
from src.document_manager import DocumentManager
from src.embeddings import Embedder
from src.hybrid_search import reciprocal_rank_fusion
from src.keyword_search import KeywordIndex, tokenize
from src.text_chunker import split_text
from src.vector_search import VectorIndex
from utils.config import SAMPLE_DIR

QUERIES = {
    "Home loan interest rate": ("home_loan", "interest_rates"),
    "Personal loan eligibility": ("personal_loan",),
    "Credit card annual fees": ("credit_card",),
    "Savings account minimum balance": ("savings_account",),
    "Education loan repayment period": ("education_loan",),
}


class StandInEmbedder:
    """Bag-of-words vectors. NOT semantic; only for testing the plumbing."""
    model_name = "stand-in"

    def encode(self, texts):
        out = np.zeros((len(texts), 256), dtype="float32")
        for row, text in enumerate(texts):
            for token in tokenize(text):
                out[row, zlib.crc32(token.encode()) % 256] += 1
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


class LoaderAndChunkerTests(unittest.TestCase):
    def test_pdf_keeps_page_numbers(self):
        pages = load_path(SAMPLE_DIR / "home_loan_policy.pdf")
        self.assertEqual([p.page_number for p in pages], [1, 2, 3])

    def test_txt_has_no_page_number(self):
        pages = load_document("a.txt", b"Savings account rules.")
        self.assertIsNone(pages[0].page_number)

    def test_bad_files_raise_clear_errors(self):
        blank = io.BytesIO()
        writer = PdfWriter()
        writer.add_blank_page(width=100, height=100)
        writer.write(blank)
        cases = [("a.txt", b""), ("a.txt", b"   \n "), ("a.pdf", b"not a pdf"),
                 ("a.pdf", blank.getvalue()), ("a.docx", b"x")]
        for name, data in cases:
            with self.subTest(name=name, data=data[:10]):
                with self.assertRaises(DocumentError):
                    load_document(name, data)
        with self.assertRaises(DocumentError):
            load_path("missing.txt")

    def test_chunks_respect_size_and_keep_all_words(self):
        text = " ".join(f"Sentence number {i} is about loans." for i in range(100))
        chunks = split_text(text, 500, 80)
        self.assertGreater(len(chunks), 3)
        self.assertTrue(all(len(c) <= 500 for c in chunks))
        self.assertTrue(set(text.split()) <= set(" ".join(chunks).split()))
        self.assertIn(chunks[0][-30:], chunks[1])  # overlap
        self.assertTrue(all(len(c) <= 50 for c in split_text("x" * 300, 50, 10)))
        self.assertEqual(split_text("  "), [])


class IndexTests(unittest.TestCase):
    def test_faiss_returns_nearest_first(self):
        index = VectorIndex()
        index.build(np.eye(3, dtype="float32"))
        results = index.search(np.array([0, 1, 0], dtype="float32"), 5)
        self.assertEqual(results[0][0], 1)
        self.assertEqual(len(results), 3)

    def test_bm25_works_on_tiny_collections(self):
        self.assertGreater(KeywordIndex(["home loan rate"]).search("loan", 5)[0][1], 0)
        index = KeywordIndex(["annual fee of card", "minimum balance"])
        self.assertEqual([i for i, _ in index.search("fees", 5)], [0])
        self.assertEqual(index.search("", 5), [])
        self.assertEqual(index.search("zebra", 5), [])

    def test_rrf_formula_and_merge(self):
        fused = reciprocal_rank_fusion(
            {"vector": ["a", "b", "c"], "keyword": ["c", "a", "d"]}, k=60, top_k=5)
        self.assertEqual([f["id"] for f in fused], ["a", "c", "b", "d"])
        self.assertAlmostEqual(fused[0]["score"], 1 / 61 + 1 / 62)
        self.assertEqual(fused[1]["ranks"], {"vector": 3, "keyword": 1})


class ManagerTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.store = Path(folder.name)
        self.manager = self.new_manager()
        results = self.manager.load_samples()
        self.assertTrue(all(r.status == "added" for r in results), results)

    def new_manager(self):
        return DocumentManager(self.store, StandInEmbedder())

    def test_sample_queries_in_all_three_methods(self):
        for query, expected in QUERIES.items():
            for search in (self.manager.vector_search, self.manager.keyword_search,
                           self.manager.hybrid_search):
                with self.subTest(query=query, method=search.__name__):
                    results = search(query)
                    self.assertEqual(len(results), 5)
                    self.assertTrue(any(r["document"].startswith(expected)
                                        for r in results[:3]))

    def test_hybrid_has_no_duplicates_and_is_sorted(self):
        results = self.manager.hybrid_search("Home loan interest rate")
        self.assertEqual(len({r["id"] for r in results}), len(results))
        scores = [r["score"] for r in results]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_empty_query(self):
        for search in (self.manager.vector_search, self.manager.keyword_search,
                       self.manager.hybrid_search):
            self.assertEqual(search("   "), [])

    def test_duplicates_are_not_indexed_twice(self):
        count = self.manager.chunk_count
        self.assertEqual(self.manager.load_samples(), [])
        data = (SAMPLE_DIR / "credit_card_terms.txt").read_bytes()
        self.assertEqual(self.manager.add_document("copy.txt", data).status, "duplicate")
        # Different bytes, same text: the file is listed, its chunks are not repeated.
        self.manager.add_document("copy2.txt", data + b"\n\n")
        self.assertEqual(self.manager.chunk_count, count)

    def test_upload_update_and_persistence(self):
        first = self.manager.add_document("locker.txt", b"Locker rent is Rs. 2000 yearly.")
        self.assertEqual(first.status, "added")
        second = self.manager.add_document("locker.txt", b"Locker rent is Rs. 2500 yearly.")
        self.assertEqual(second.status, "updated")
        reloaded = self.new_manager()
        self.assertEqual(reloaded.chunk_count, self.manager.chunk_count)
        self.assertEqual(reloaded.vectors.size, reloaded.chunk_count)
        top = reloaded.keyword_search("locker rent")
        self.assertEqual(len(top), 1)
        self.assertIn("2500", top[0]["text"])
        self.assertEqual(reloaded.vector_search("locker rent")[0]["document"], "locker.txt")

    def test_invalid_upload_leaves_index_unchanged(self):
        count = self.manager.chunk_count
        self.assertEqual(self.manager.add_document("bad.pdf", b"junk").status, "error")
        self.assertEqual(self.manager.chunk_count, count)

    def test_damaged_index_is_rebuilt(self):
        (self.store / "faiss.index").write_bytes(b"broken")
        reloaded = self.new_manager()
        self.assertEqual(reloaded.vectors.size, self.manager.chunk_count)
        (self.store / "metadata.json").write_text("{oops", encoding="utf-8")
        reset = self.new_manager()
        self.assertEqual(reset.chunk_count, 0)
        self.assertTrue(reset.warning)


class RealModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.embedder = Embedder()
        try:
            cls.embedder.model
        except Exception as exc:
            raise unittest.SkipTest(f"embedding model unavailable: {exc}")

    def test_embedding_generation(self):
        vectors = self.embedder.encode(["housing finance", "home loan", "credit card"])
        self.assertEqual(vectors.shape, (3, 384))
        np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, rtol=1e-5)
        self.assertGreater(vectors[0] @ vectors[1], vectors[0] @ vectors[2])

    def test_sample_queries_semantic(self):
        with tempfile.TemporaryDirectory() as folder:
            manager = DocumentManager(folder, self.embedder)
            manager.load_samples()
            for query, expected in QUERIES.items():
                with self.subTest(query=query):
                    results = manager.vector_search(query)
                    self.assertTrue(any(r["document"].startswith(expected)
                                        for r in results[:3]), results)


if __name__ == "__main__":
    unittest.main()
