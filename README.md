# 📄 Chat with your PDF — a beginner RAG project

Upload a PDF and ask questions about it. The app answers **only from the PDF**
and shows you exactly which chunks it retrieved, so you can see how
Retrieval-Augmented Generation (RAG) works.

Everything runs locally with [Ollama](https://ollama.com), so there are no API keys and no costs.

## How it works

```
PDF ──▶ load ──▶ chunk ──▶ embed ──▶ ChromaDB
                                        │
question ──▶ embed ──▶ find closest chunks ──▶ LLM ──▶ answer + page numbers
```

| Step | Where | What happens |
|---|---|---|
| 1. Load | `rag.load_pdf` | Extract text from each page |
| 2. Chunk | `rag.chunk_pages` | Split text into overlapping ~800-char pieces |
| 3. Embed | `rag.embed` | Turn each chunk into a vector with `nomic-embed-text` |
| 4. Store | `rag.index_pdf` | Save chunks + vectors + page numbers in ChromaDB |
| 5. Retrieve | `rag.retrieve` | Embed the question, find the *k* most similar chunks |
| 6. Generate | `rag.answer` | Send question + chunks to `llama3.2:3b` with "answer only from context" |

## Setup

```bash
# 1. Install Ollama and pull the two models
brew install ollama
brew services start ollama
ollama pull llama3.2:3b
ollama pull nomic-embed-text

# 2. Install Python dependencies (Python 3.10–3.13)
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 3. Run
streamlit run app.py
```

## Experiments to try

- **Chunk size:** set it to 200, then 2000. What happens to answer quality?
- **Overlap 0:** do answers break when a fact is split across two chunks?
- **k = 1 vs k = 10:** too little context, or too much noise?
- **Off-topic questions:** ask something not in the PDF. Does it refuse? Look at the distances.
- **Scanned PDFs:** these have no extractable text, so the app can't read them (a reason to learn OCR).
