"""Streamlit interface. All RAG logic lives in rag.py."""

import io

import streamlit as st

import rag

# "wide" uses the full browser width instead of a narrow centered column.
st.set_page_config(page_title="Chat with your PDF", page_icon="📄", layout="wide")


def show_chunks(chunks):
    for c in chunks:
        with st.container(border=True):
            st.markdown(f"**Page {c['page']}** · distance `{c['distance']:.3f}`")
            st.caption(c["text"])


# --- Sidebar: upload + settings ----------------------------------------------
with st.sidebar:
    st.header("📄 Your PDF")
    uploaded = st.file_uploader("Upload a PDF", type="pdf")

    st.header("RAG settings")
    chunk_size = st.slider("Chunk size (characters)", 200, 2000, 800, 100)
    overlap = st.slider("Chunk overlap (characters)", 0, 400, 150, 50)
    top_k = st.slider("Chunks to retrieve (k)", 1, 10, 4)
    st.caption(
        "Changing chunk size or overlap re-indexes the PDF. "
        "Try extreme values and see how the answers change."
    )

st.title("Chat with your PDF")
st.caption("A beginner RAG app: local embeddings + local LLM via Ollama.")

if not uploaded:
    st.info("👈 Upload a PDF in the sidebar to get started.")
    st.stop()

# --- Index the PDF -----------------------------------------------------------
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

with st.sidebar:
    st.success(f"Indexed **{uploaded.name}** into {collection.count()} chunks.")

# Chat history, kept separately for each PDF + chunk settings
key = f"history_{collection.name}"
history = st.session_state.setdefault(key, [])

chat_col, chunks_col = st.columns([3, 2], gap="large")

# The chat box is pinned to the bottom of the page.
question = st.chat_input("Ask a question about the PDF")

with chat_col:
    for turn in history:
        with st.chat_message("user"):
            st.write(turn["question"])
        with st.chat_message("assistant"):
            st.write(turn["answer"])

    if question:
        with st.chat_message("user"):
            st.write(question)
        with st.chat_message("assistant"):
            with st.spinner("Retrieving and thinking..."):
                chunks = rag.retrieve(collection, question, top_k)
                reply = rag.answer(question, chunks)
            st.write(reply)
        history.append({"question": question, "answer": reply, "chunks": chunks})

    if not history:
        st.write("Ask your first question using the box at the bottom.")

# Right panel: what the retriever found for the latest question.
# Seeing this is the most useful part for learning how RAG works.
with chunks_col:
    st.subheader("🔍 Retrieved chunks")
    if history:
        st.caption(f"For: *{history[-1]['question']}*  ·  lower distance = closer match")
        show_chunks(history[-1]["chunks"])
    else:
        st.caption("The chunks used for each answer will appear here.")
