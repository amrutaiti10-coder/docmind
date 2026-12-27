"""Streamlit UI:  streamlit run app.py"""
import tempfile
from pathlib import Path

import streamlit as st

from docmind import DocMind

st.set_page_config(page_title="DocMind", page_icon="📚", layout="wide")
st.title("📚 DocMind: ask your documents")
st.caption("Hybrid BM25 + semantic retrieval with cited, grounded answers. Abstains when evidence is weak.")

with st.sidebar:
    st.header("Knowledge base")
    uploaded = st.file_uploader("Upload .txt / .md / .pdf", accept_multiple_files=True)
    use_sample = st.checkbox("Use bundled sample docs", value=not uploaded)
    method = st.selectbox("Retrieval", ["hybrid", "bm25", "dense"])
    k = st.slider("Passages to retrieve", 1, 8, 4)
    mode = st.selectbox("Answer mode", ["auto", "extractive", "llm"],
                        help="'auto' uses Claude when ANTHROPIC_API_KEY is set, else extractive.")


@st.cache_resource(show_spinner="Indexing documents...")
def build(files: tuple, sample: bool):
    folder = Path("data/sample_docs") if sample and not files else Path(tempfile.mkdtemp())
    for name, data in files:
        (folder / name).write_bytes(data)
    return DocMind(max_words=90, overlap_words=25).index(folder)


dm = build(tuple((f.name, f.getvalue()) for f in uploaded or []), use_sample)
st.sidebar.success(f"{len(dm.chunks)} chunks indexed")

question = st.text_input("Ask a question", placeholder="Why does Adam use a bias correction term?")
if question:
    try:
        ans = dm.ask(question, k=k, method=method, mode=mode)
    except ImportError:
        st.error("LLM mode needs the `anthropic` package. Install it with `pip install anthropic`, or choose **extractive** mode.")
        st.stop()
    except Exception:
        if mode == "llm":
            st.error("LLM mode could not run. Check that ANTHROPIC_API_KEY is set and has credit, or choose **extractive** mode.")
            st.stop()
        raise
    (st.success if ans.confident else st.warning)(ans.text)
    st.caption(f"mode: {ans.mode}")
    with st.expander("Retrieved passages", expanded=True):
        for hit, src in zip(dm.search(question, k, method), ans.sources):
            st.markdown(f"**[{src['n']}] {hit['source']}** · score {hit['score']:.4f}")
            st.write(hit["text"].lstrip("#").strip())
