"""Streamlit dashboard. Run with:  streamlit run app.py"""
from __future__ import annotations

import html
import re

import pandas as pd
import streamlit as st

from src.document_manager import DocumentManager
from src.keyword_search import normalise, tokenize
from utils.config import DISCLAIMER, MAX_FILE_MB, RRF_K

st.set_page_config(page_title="Banking Hybrid RAG Search", page_icon="🏦", layout="wide")

STYLE = """<style>
.hero{background:linear-gradient(120deg,#0b2545,#13315c);color:#fff;padding:22px 26px;
      border-radius:12px;border-bottom:4px solid #c9a227}
.hero h1{margin:0;font-size:1.6rem;color:#fff}.hero p{margin:6px 0 0;color:#dbe4f0}
.chip{display:inline-block;background:#eef3fa;color:#0b2545;border:1px solid #c5d3e8;
      border-radius:16px;padding:3px 12px;margin:0 6px 6px 0;font-size:.85rem}
.card{background:#fff;color:#1c2833;border:1px solid #d9e1ec;border-left:5px solid #13315c;
      border-radius:8px;padding:12px 16px;font-family:sans-serif}
.card .head{display:flex;justify-content:space-between;gap:12px;font-weight:600}
.card .score{color:#8a6d0b;white-space:nowrap}
.card .meta{color:#5d6d7e;font-size:.82rem;margin:3px 0 8px}
.card .body{line-height:1.5;font-size:.93rem}
.card mark{background:#ffe9a8;padding:0 1px}
</style>"""


@st.cache_resource(show_spinner="Loading the model and indexing sample documents...")
def get_manager() -> DocumentManager:
    manager = DocumentManager()
    failed = [r.message for r in manager.load_samples() if r.status == "error"]
    if failed:
        # Raising stops Streamlit from caching a half-built index.
        raise RuntimeError(" | ".join(failed))
    return manager


def highlight(text: str, query: str) -> str:
    """Escape the text, then mark words that match query terms."""
    terms = set(tokenize(query))
    parts = re.split(r"([A-Za-z0-9]+)", text)
    return "".join(
        f"<mark>{html.escape(p)}</mark>" if normalise(p.lower()) in terms
        else html.escape(p) for p in parts)


def show_results(results: list[dict], query: str, label: str, mark: bool,
                 empty: str) -> None:
    if not results:
        st.info(empty)
        return
    for r in results:
        page = f"Page {r['page']}" if r["page"] else "Page: not available (text file)"
        meta = f"{r['category']} · {page}"
        if "vector_rank" in r:
            meta += (f" · Vector rank: {r['vector_rank'] or '-'}"
                     f" · Keyword rank: {r['keyword_rank'] or '-'}")
        body = highlight(r["text"], query) if mark else html.escape(r["text"])
        st.html(
            f"{STYLE}<div class='card'><div class='head'>"
            f"<span>#{r['rank']} · {html.escape(r['document'])}</span>"
            f"<span class='score'>{label}: {r['score']:.4f}</span></div>"
            f"<div class='meta'>{html.escape(meta)}</div>"
            f"<div class='body'>{body}</div></div>")


def upload_panel(manager: DocumentManager) -> None:
    st.sidebar.header("Document Upload")
    files = st.sidebar.file_uploader(
        f"PDF or TXT (max {MAX_FILE_MB} MB each)", type=["pdf", "txt"],
        accept_multiple_files=True)
    if st.sidebar.button("Process and index", type="primary"):
        if not files:
            st.sidebar.warning("Choose at least one file first.")
        else:
            bar = st.sidebar.progress(0.0, text="Starting...")
            messages = []
            for i, file in enumerate(files, start=1):
                bar.progress((i - 1) / len(files), text=f"Indexing {file.name}")
                messages.append(manager.add_document(file.name, file.getvalue()))
            bar.progress(1.0, text="Done")
            for result in messages:
                show = {"error": st.sidebar.error, "duplicate": st.sidebar.info}
                show.get(result.status, st.sidebar.success)(result.message)

    with st.sidebar.expander("Indexed documents"):
        rows = [{"Document": name, "Category": info["category"], "Source": info["source"]}
                for name, info in manager.documents.items()]
        st.dataframe(pd.DataFrame(rows), hide_index=True)
    if st.sidebar.button("Reset to sample documents"):
        manager.reset_to_samples()
        st.rerun()


def comparison_table(vector: list[dict], keyword: list[dict], hybrid: list[dict]) -> None:
    def cell(results, i):
        if i >= len(results):
            return "-"
        r = results[i]
        page = f", p.{r['page']}" if r["page"] else ""
        return f"{r['document']}{page}: {r['text'][:60]}..."

    size = max(len(vector), len(keyword), len(hybrid))
    st.dataframe(pd.DataFrame(
        [{"Rank": i + 1, "Vector": cell(vector, i), "BM25": cell(keyword, i),
          "Hybrid (RRF)": cell(hybrid, i)} for i in range(size)]), hide_index=True)


def main() -> None:
    st.html(STYLE + "<div class='hero'><h1>🏦 Banking Document Search Using Hybrid RAG</h1>"
            "<p>Compare semantic search, BM25 keyword search and Reciprocal Rank Fusion "
            "over banking documents.</p></div>")
    st.caption(f"⚠️ {DISCLAIMER}")

    try:
        manager = get_manager()
    except Exception as exc:
        st.error(f"Could not start the search engine: {exc}")
        st.stop()
    if manager.warning:
        st.warning(manager.warning)

    upload_panel(manager)  # runs first so the counts below are up to date

    left, middle, right = st.columns(3)
    left.metric("Indexed documents", manager.document_count)
    middle.metric("Indexed chunks", manager.chunk_count)
    right.metric("Categories", len(manager.categories))
    st.html(STYLE + "".join(f"<span class='chip'>{html.escape(c)}</span>"
                            for c in manager.categories))

    with st.form("search"):
        query = st.text_input("Ask about a banking product or policy",
                              placeholder="Home loan interest rate")
        submitted = st.form_submit_button("Search", type="primary")
    st.caption("Try: Home loan interest rate · Personal loan eligibility · "
               "Credit card annual fees · Savings account minimum balance · "
               "Education loan repayment period")

    if submitted:
        st.session_state["query"] = query.strip()
    active = st.session_state.get("query")
    if active is None:
        return
    if not active:
        st.warning("Please type a search query.")
        return

    try:
        vector = manager.vector_search(active)
        keyword = manager.keyword_search(active)
        hybrid = manager.hybrid_search(active)
    except Exception as exc:
        st.error(f"Search failed: {exc}")
        return

    st.subheader(f"Results for “{active}”")
    tab1, tab2, tab3, tab4 = st.tabs(
        ["Vector Similarity Search", "Keyword Search (BM25)",
         "Hybrid Search (RRF)", "Side-by-side"])
    with tab1:
        st.caption("Cosine similarity of meaning. Higher is closer.")
        show_results(vector, active, "Similarity", False, "No documents are indexed.")
    with tab2:
        st.caption("Exact word relevance. Matching words are highlighted.")
        show_results(keyword, active, "BM25", True,
                     "No indexed text contains these keywords.")
    with tab3:
        st.caption(f"Sum of 1 / ({RRF_K} + rank) over both retrievers.")
        show_results(hybrid, active, "RRF", True, "No documents are indexed.")
    with tab4:
        comparison_table(vector, keyword, hybrid)


main()
