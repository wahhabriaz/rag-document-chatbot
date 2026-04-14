# RAG Document Chatbot

A production-style Retrieval-Augmented Generation (RAG) chatbot that lets you upload documents and ask questions about their content. Built with LangChain, FAISS, and Streamlit, with clean support for multiple LLM providers.

---

## Features

- Upload PDF, DOCX, and TXT documents
- Ask natural language questions about your documents
- Answers grounded in retrieved document context (reduced hallucinations)
- Source chunk attribution shown in the UI
- Switch between LLM providers without changing business logic
- Provider support: OpenAI, Google Gemini, Ollama (local)

---

## Tech Stack

| Layer            | Technology                    |
| ---------------- | ----------------------------- |
| UI               | Streamlit                     |
| Orchestration    | LangChain                     |
| LLM Providers    | OpenAI, Google Gemini, Ollama |
| Embeddings       | OpenAI, Gemini, Ollama        |
| Vector Store     | FAISS                         |
| Document Parsing | pypdf, python-docx            |
| Config           | python-dotenv                 |

---

## Architecture

```
app/            → Streamlit UI entry point
config/         → Settings and environment variable loading
core/
  ingestion/    → Document loading and text chunking
  embeddings/   → Embedding provider abstraction
  vectorstore/  → FAISS vector store wrapper
  retrieval/    → Similarity search and retriever setup
  llm/          → LLM provider abstraction
  rag/          → RAG orchestration pipeline
utils/          → Shared helpers and logging
data/uploads/   → Uploaded files (gitignored)
```

---

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/wahhabriaz/rag-document-chatbot
cd rag-document-chatbot
```

### 2. Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate       # macOS/Linux
.venv\Scripts\activate          # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

```bash
cp .env.example .env
# Edit .env and add your API keys
```

### 5. Run the app

```bash
streamlit run app/main.py
```

---

## Environment Variables

| Variable             | Description                                        | Default                  |
| -------------------- | -------------------------------------------------- | ------------------------ |
| `LLM_PROVIDER`       | Active LLM provider (`openai`, `gemini`, `ollama`) | `openai`                 |
| `OPENAI_API_KEY`     | OpenAI API key                                     | —                        |
| `OPENAI_MODEL`       | OpenAI model name                                  | `gpt-4o-mini`            |
| `GOOGLE_API_KEY`     | Google Gemini API key                              | —                        |
| `GEMINI_MODEL`       | Gemini model name                                  | `gemini-1.5-flash`       |
| `OLLAMA_BASE_URL`    | Ollama local server URL                            | `http://localhost:11434` |
| `OLLAMA_MODEL`       | Ollama model name                                  | `llama3.2`               |
| `EMBEDDING_PROVIDER` | Embedding provider                                 | `openai`                 |
| `CHUNK_SIZE`         | Document chunk size (tokens)                       | `1000`                   |
| `CHUNK_OVERLAP`      | Chunk overlap (tokens)                             | `200`                    |
| `MAX_RETRIEVAL_DOCS` | Number of chunks to retrieve                       | `4`                      |

---

## Screenshots

> Coming soon after UI phase is complete.

---

## Future Improvements

- Chroma vector store as an alternative to FAISS
- Persistent vector store across sessions
- Multi-document management (add/remove)
- Streaming LLM responses
- Docker deployment
- Cloud storage for uploads
- Authentication layer

---

## License

MIT
