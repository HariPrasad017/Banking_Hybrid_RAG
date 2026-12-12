# Banking Document Search Using Hybrid RAG

## 1. Project overview
A Streamlit application that searches banking documents (savings accounts, home, personal and
education loans, credit cards, interest rates, terms and conditions) with three methods shown
side by side: vector similarity, BM25 keyword search and a hybrid ranking using Reciprocal
Rank Fusion (RRF). It runs on a CPU with free, open-source tools and needs no API key.

> The sample documents are **fictional demonstration data**, not actual bank rates or offers.

## 2. Problem statement
Banking information is spread across long documents. Keyword search misses paraphrases
("housing finance" for "home loan"). Semantic search can miss exact terms, figures and codes.
Combining the two gives a more reliable ranking than relying on either one.

## 3. System architecture
```
PDF / TXT -> document_loader -> text_chunker -> embeddings -> FAISS (vector_search)
              (text + page)      (~500 chars)        \
                                                      -> BM25 (keyword_search)

Query -> vector_search  (top 20) --\
Query -> keyword_search (top 20) ---> hybrid_search (RRF, k=60) -> top 5
```
`document_manager.py` coordinates ingestion, storage and search. `app.py` is only the UI.

```
banking_hybrid_rag/
  app.py                   Streamlit dashboard
  requirements.txt
  data/sample_documents/   6 TXT files and 1 three-page PDF
  src/                     loader, chunker, embeddings, vector, keyword, hybrid, manager
  utils/config.py          all settings
  tests/test_pipeline.py
  vector_store/            faiss.index + metadata.json (created at first run)
  models/                  embedding model cache (created at first run)
```

## 4. Technologies used
Python, Streamlit, sentence-transformers (`all-MiniLM-L6-v2`, 384 dimensions), FAISS,
rank_bm25, PyPDF, Pandas, NumPy.

## 5. Hybrid RAG workflow
1. Extract text page by page.
2. Split into chunks of at most 500 characters with about 80 characters of overlap.
3. Index each chunk (prefixed with its document name, for context) in FAISS and BM25.
4. Save vectors and metadata to `vector_store/`.
5. For a query, run both retrievers independently.
6. Fuse their rankings with RRF and show all three lists.

This project implements the **retrieval** part of RAG. It returns source passages and does not
generate a written answer, because no LLM is used.

**Duplicates:** an identical file is skipped; identical chunk text is indexed once; uploading a
changed file under the same name replaces the old version.

## 6. Vector similarity search
The model turns text into a vector that represents meaning. Vectors are normalised and stored
in a FAISS `IndexFlatIP`, so the inner product equals cosine similarity (higher is closer).
It always returns the nearest chunks, even for unrelated queries.

## 7. BM25 keyword search
BM25 scores a chunk higher when it contains the query words often, gives rare words more weight
and adjusts for chunk length. Text is lower-cased, stop words are removed and simple plurals are
normalised. Only chunks sharing at least one term are returned, so there may be fewer than 5.
We use a non-negative IDF so that scores stay sensible on very small collections.

## 8. Reciprocal Rank Fusion
`RRF(chunk) = sum of 1 / (60 + rank)` over the lists containing the chunk (rank starts at 1).
BM25 and cosine scores are on different scales, so only ranks are used.
Example: rank 1 in vector and rank 3 in BM25 gives 1/61 + 1/63 = 0.0323.
Each retriever supplies its top 20 candidates, so a hybrid result can show a rank below 5.

## 9-11. Installation (Windows PowerShell)
Install 64-bit Python 3.11 or newer from python.org (tick "Add python.exe to PATH").
Unzip the project, open PowerShell in the `banking_hybrid_rag` folder, then:
```powershell
py -m venv venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 12. Running the application
```powershell
streamlit run app.py
```
Open http://localhost:8501. The first run downloads the model (about 90 MB) into `models/` and
indexes the samples. Later runs reuse both and work without internet.

## 13. Example queries
- Home loan interest rate
- Personal loan eligibility
- Credit card annual fees
- Savings account minimum balance
- Education loan repayment period

## 14. Expected output
With only the samples loaded, the dashboard shows 7 documents. A search fills four tabs:
Vector (similarity score), Keyword (BM25 score, matches highlighted), Hybrid (RRF score and the
rank from each retriever) and a side-by-side table. For "Home loan interest rate", expect
passages from `home_loan_policy.pdf` (page 2 states 8.40% to 9.65%) and
`interest_rates_sheet.txt` near the top. Each result shows document name, text and page number
(TXT files have no pages).

## Testing
```powershell
python -m unittest -v
```
Covers PDF/TXT loading, errors, chunking, FAISS, BM25, RRF, the five sample queries, duplicate
handling, persistence and index recovery. These use a small stand-in encoder so they run
offline. `RealModelTests` check real embedding generation and semantic retrieval; make sure
they show `ok` and not `skipped` on your machine.

## Troubleshooting
| Problem | Fix |
|---|---|
| Model download fails | Check internet or proxy for the first run |
| `DLL load failed` when importing torch | Install the Microsoft Visual C++ Redistributable (x64) |
| `streamlit` not recognised | Activate the venv, or run `python -m streamlit run app.py` |
| Start completely fresh | Stop the app and delete the files in `vector_store/` |

## 15. Limitations
- No generated answers; retrieval only.
- Scanned PDFs are not supported (no OCR). Tables may extract poorly.
- English-focused model and tokenizer.
- Indexes are rebuilt on each upload, which suits hundreds of documents, not millions.
- One shared document store; no login or access control. Do not upload real customer data.

## 16. Future enhancements
- Answer generation with a free local LLM (for example via Ollama), citing sources.
- Cross-encoder re-ranking of hybrid results.
- OCR for scanned PDFs; category filters; per-document delete.
- Evaluation with Recall@5 and MRR on a labelled query set.

## Team of four
| Member | Responsibility | Files | Deliverables |
|---|---|---|---|
| 1 | Ingestion, PDF processing, chunking | `document_loader.py`, `text_chunker.py`, sample documents | Page-aware text extraction, error handling, chunking tests |
| 2 | Embeddings and vector search | `embeddings.py`, `vector_search.py` | Model caching, FAISS index, semantic retrieval tests |
| 3 | Keyword and hybrid search | `keyword_search.py`, `hybrid_search.py` | BM25 retrieval, RRF, ranking comparison for the sample queries |
| 4 | Frontend, integration, testing, docs | `app.py`, `document_manager.py`, `tests/`, README | Dashboard, persistence and duplicate handling, test report, demo |
