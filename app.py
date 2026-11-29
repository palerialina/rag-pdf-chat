"""Streamlit interface. All RAG logic lives in rag.py."""

import io

import streamlit as st

import rag

st.set_page_config(page_title="Chat with your PDF", page_icon="📄")
st.title("📄 Chat with your PDF")
st.caption("A beginner RAG app: local embeddings + local LLM via Ollama.")

# Sidebar: settings you can experiment with
with st.sidebar:
    st.header("RAG settings")
    chunk_size = st.slider("Chunk size (characters)", 200, 2000, 800, 100)
    overlap = st.slider("Chunk overlap (characters)", 0, 400, 150, 50)
    top_k = st.slider("Chunks to retrieve (k)", 1, 10, 4)
    st.caption(
        "Changing chunk size or overlap re-indexes the PDF. "
        "Try extreme values and see how the answers change."
    )

uploaded = st.file_uploader("Upload a PDF", type="pdf")
if not uploaded:
    st.info("Upload a PDF to get started.")
    st.stop()

file_bytes = uploaded.getvalue()
try:
    with st.spinner("Reading, chunking and embedding the PDF..."):
        collection = rag.index_pdf(
            file_bytes, io.BytesIO(file_bytes), chunk_size, overlap
        )
except ValueError as e:
    st.error(str(e))
    st.stop()
except Exception as e:
    st.error(f"Couldn't reach Ollama. Is it running? (`ollama serve`)\n\n{e}")
    st.stop()

st.success(f"Indexed **{uploaded.name}** into {collection.count()} chunks.")

# Chat history (kept per PDF + settings)
key = f"history_{collection.name}"
st.session_state.setdefault(key, [])

for turn in st.session_state[key]:
    with st.chat_message("user"):
        st.write(turn["question"])
    with st.chat_message("assistant"):
        st.write(turn["answer"])
        with st.expander("Retrieved chunks"):
            for c in turn["chunks"]:
                st.markdown(f"**Page {c['page']}** · distance `{c['distance']:.3f}`")
                st.text(c["text"])

question = st.chat_input("Ask a question about the PDF")
if question:
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        with st.spinner("Retrieving and thinking..."):
            chunks = rag.retrieve(collection, question, top_k)
            reply = rag.answer(question, chunks)
        st.write(reply)
        # Showing what was retrieved is the most useful part for learning
        with st.expander("Retrieved chunks", expanded=True):
            for c in chunks:
                st.markdown(f"**Page {c['page']}** · distance `{c['distance']:.3f}`")
                st.text(c["text"])
    st.session_state[key].append(
        {"question": question, "answer": reply, "chunks": chunks}
    )
