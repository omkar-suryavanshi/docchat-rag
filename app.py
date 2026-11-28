"""Streamlit UI:  streamlit run app.py"""
from pathlib import Path
import tempfile

import streamlit as st

from docchat.ingest import load_pdf
from docchat.retrieval import HybridRetriever, DenseIndex
from docchat.generate import answer, llm_configured

st.set_page_config(page_title="DocChat", page_icon="📄", layout="wide")


@st.cache_resource
def dense_model():
    return DenseIndex()


@st.cache_resource(show_spinner="Indexing documents…")
def build_index(files: tuple[tuple[str, bytes], ...], chunk_size: int):
    chunks = []
    with tempfile.TemporaryDirectory() as tmp:
        for name, data in files:
            p = Path(tmp) / name
            p.write_bytes(data)
            chunks.extend(load_pdf(p, size=chunk_size))
    dense = DenseIndex.__new__(DenseIndex)       # reuse the cached model
    dense.model, dense.index = dense_model().model, None
    return chunks, HybridRetriever([c.text for c in chunks], dense)


st.title("📄 DocChat")
st.caption("Ask questions about your PDFs. Answers cite the exact file and page.")

with st.sidebar:
    st.header("Documents")
    uploads = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)
    sample_dir = Path(__file__).parent / "sample_docs"
    use_samples = st.checkbox("Use sample documents", value=not uploads and sample_dir.exists())
    st.header("Settings")
    mode = st.radio("Retrieval", ["hybrid", "dense", "bm25"], help="Hybrid = BM25 keywords + embeddings, fused with RRF")
    k = st.slider("Passages to use", 1, 10, 4)
    chunk_size = st.select_slider("Chunk size (words)", [100, 150, 180, 250, 350], value=180)
    st.markdown(f"**Answer mode:** {'🤖 LLM' if llm_configured() else '✂️ Extractive (no API key set)'}")

files = [(f.name, f.getvalue()) for f in uploads or []]
if use_samples and sample_dir.exists():
    files += [(p.name, p.read_bytes()) for p in sorted(sample_dir.glob("*.pdf"))]

if not files:
    st.info("Upload one or more PDFs in the sidebar (or tick *Use sample documents*) to start.")
    st.stop()

chunks, retriever = build_index(tuple(files), chunk_size)
st.sidebar.success(f"{len(files)} file(s) · {len(chunks)} chunks indexed")

if "history" not in st.session_state:
    st.session_state.history = []

for q, a, ctx in st.session_state.history:
    st.chat_message("user").write(q)
    with st.chat_message("assistant"):
        st.markdown(a)

question = st.chat_input("Ask something about your documents…")
if question:
    st.chat_message("user").write(question)
    ids = retriever.search(question, k=k, mode=mode)
    contexts = [chunks[i].to_dict() for i in ids]
    text, how = answer(question, contexts, retriever.dense.encode)
    with st.chat_message("assistant"):
        st.markdown(text)
        with st.expander(f"Sources ({how} answer, {mode} retrieval)"):
            for n, c in enumerate(contexts, 1):
                st.markdown(f"**[{n}] {c['source']} — page {c['page']}**")
                st.caption(c["text"][:600] + ("…" if len(c["text"]) > 600 else ""))
    st.session_state.history.append((question, text, contexts))
