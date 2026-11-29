"""
The RAG pipeline, one function per step:

    1. load_pdf        PDF  -> text (one string per page)
    2. chunk_pages     text -> small overlapping chunks
    3. embed           text -> vector (a list of numbers capturing meaning)
    4. index_pdf       store chunks + vectors in ChromaDB
    5. retrieve        question -> the most similar chunks
    6. answer          question + chunks -> answer from the LLM

Everything runs locally through Ollama, so no API key is needed.
"""

import hashlib

import chromadb
import ollama
from pypdf import PdfReader

EMBED_MODEL = "nomic-embed-text"  # turns text into vectors
CHAT_MODEL = "llama3.2:3b"        # writes the final answer

# Chroma saves the vector database in this folder, so a PDF you already
# indexed doesn't need re-embedding next time.
db = chromadb.PersistentClient(path="chroma_db")


# --- Step 1: Load ------------------------------------------------------------
def load_pdf(file) -> list[tuple[int, str]]:
    """Return a list of (page_number, page_text) pairs."""
    reader = PdfReader(file)
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            pages.append((i, text))
    return pages


# --- Step 2: Chunk -----------------------------------------------------------
def chunk_pages(pages, chunk_size=800, overlap=150) -> list[dict]:
    """
    Split each page into chunks of about `chunk_size` characters.

    Neighbouring chunks share `overlap` characters, so a sentence cut at a
    chunk boundary still appears whole in at least one chunk.
    Try different values here and see how the answers change.
    """
    chunks = []
    step = chunk_size - overlap
    for page_num, text in pages:
        text = " ".join(text.split())  # collapse messy PDF whitespace
        for start in range(0, len(text), step):
            piece = text[start:start + chunk_size]
            if len(piece) > 50:  # skip tiny leftover scraps
                chunks.append({"text": piece, "page": page_num})
    return chunks


# --- Step 3: Embed -----------------------------------------------------------
def embed(texts: list[str]) -> list[list[float]]:
    """Turn each text into a vector. Similar meaning gives nearby vectors."""
    response = ollama.embed(model=EMBED_MODEL, input=texts)
    return response["embeddings"]


# --- Step 4: Store -----------------------------------------------------------
def index_pdf(file_bytes: bytes, file, chunk_size=800, overlap=150):
    """Chunk, embed and store a PDF. Returns its Chroma collection."""
    # Name the collection after the file's contents and the chunk settings,
    # so re-uploading the same PDF reuses the existing index.
    digest = hashlib.md5(file_bytes).hexdigest()[:12]
    name = f"pdf_{digest}_{chunk_size}_{overlap}"
    collection = db.get_or_create_collection(
        name, metadata={"hnsw:space": "cosine"}
    )
    if collection.count() > 0:
        return collection  # already indexed

    chunks = chunk_pages(load_pdf(file), chunk_size, overlap)
    if not chunks:
        raise ValueError(
            "No text found in this PDF. It may be a scanned image, which "
            "needs OCR first."
        )

    # Embed in batches so a big PDF doesn't send one giant request.
    batch = 32
    for i in range(0, len(chunks), batch):
        part = chunks[i:i + batch]
        collection.add(
            ids=[f"chunk_{i + j}" for j in range(len(part))],
            documents=[c["text"] for c in part],
            embeddings=embed([c["text"] for c in part]),
            metadatas=[{"page": c["page"]} for c in part],
        )
    return collection


# --- Step 5: Retrieve --------------------------------------------------------
def retrieve(collection, question: str, k=4) -> list[dict]:
    """Embed the question and find the k chunks whose vectors are closest."""
    results = collection.query(query_embeddings=embed([question]), n_results=k)
    return [
        {"text": doc, "page": meta["page"], "distance": dist}
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        )
    ]


# --- Step 6: Generate --------------------------------------------------------
def answer(question: str, chunks: list[dict]) -> str:
    """Give the LLM the question plus the retrieved chunks, and nothing else."""
    context = "\n\n".join(f"[Page {c['page']}]\n{c['text']}" for c in chunks)
    prompt = f"""Answer the question using ONLY the context below.
If the context does not contain the answer, say "I couldn't find that in the PDF."
Mention the page numbers you used.

Context:
{context}

Question: {question}"""

    response = ollama.chat(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": prompt}],
    )
    return response["message"]["content"]
