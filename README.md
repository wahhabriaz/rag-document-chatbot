# RAG Document Chatbot

A portfolio-grade **Retrieval-Augmented Generation (RAG)** chatbot built with Python, LangChain, FAISS, and Streamlit. Upload documents and ask questions — every answer is grounded in your content, with source chunks shown in the UI.

Designed with a clean, modular architecture that makes it easy to swap LLM providers, embedding models, and vector stores without touching business logic.

---

## Screenshots

> _Upload, process, ask — all in one interface._

| Step | View |
|------|------|
| Provider selection + file upload | _(screenshot)_ |
| Processing progress bar | _(screenshot)_ |
| Chat with source attribution | _(screenshot)_ |

---

## Features

- **Multi-provider LLM support** — OpenAI, Google Gemini, Ollama (local)
- **Multi-provider embeddings** — same three providers, independently switchable
- **Document ingestion** — PDF, DOCX, DOC, and TXT support
- **Smart chunking** — recursive character splitting with configurable size and overlap
- **FAISS vector search** — fast in-memory similarity search with optional disk persistence
- **Grounded answers** — strict prompt instructs the LLM to answer only from retrieved context
- **Source attribution** — every response shows the chunks it was built from
- **Provider validation** — clear setup hints before you even try to process documents
- **Graceful error handling** — missing keys, bad files, and connectivity issues all surface cleanly
- **Clean Streamlit UI** — sidebar configuration, progress feedback, indexed stats

---

## How It Works

RAG splits the problem into two phases:

**Indexing** (done once when you upload documents)
```
PDF / DOCX / TXT
       ↓
   Text chunks  (RecursiveCharacterTextSplitter)
       ↓
   Embeddings   (OpenAI / Gemini / Ollama)
       ↓
   FAISS index  (stored in memory)
```

**Querying** (done on every question)
```
User question
       ↓
   Similarity search  →  top-k relevant chunks
       ↓
   Prompt = system rules + chunks as context + question
       ↓
   LLM  (OpenAI / Gemini / Ollama)
       ↓
   Grounded answer  +  source attribution
```

The LLM is explicitly instructed to say _"I couldn't find that in the uploaded documents"_ rather than hallucinate when the answer is not in the retrieved context.

---

## Architecture

The codebase is organised into independent layers. Each layer depends only on the interface of the layer below it — never on a specific implementation.

```
┌─────────────────────────────────────────────────┐
│  app/               Streamlit UI                │
├─────────────────────────────────────────────────┤
│  core/rag/          RAG orchestration pipeline  │
├───────────────────────────┬─────────────────────┤
│  core/retrieval/          │  core/llm/          │
│  core/vectorstore/        │  (LLM abstraction)  │
│  (FAISS + retriever)      │                     │
├───────────────────────────┤                     │
│  core/embeddings/         │                     │
│  (embedding abstraction)  │                     │
├───────────────────────────┴─────────────────────┤
│  core/ingestion/    loader + chunker            │
├─────────────────────────────────────────────────┤
│  config/            settings + validator        │
│  utils/             logging + helpers           │
└─────────────────────────────────────────────────┘
```

**Provider switching** uses a factory + registry pattern. Adding a new LLM provider = one new file + one line in the registry dict. The rest of the application never changes.

```python
# This is all the calling code ever does:
provider = get_llm_provider("gemini")   # or "openai" or "ollama"
llm = provider.get_llm()
```

---

## Project Structure

```
rag-document-chatbot/
│
├── app/
│   └── main.py                   # Streamlit UI entry point
│
├── config/
│   ├── settings.py               # All env var loading in one place
│   └── validator.py              # Provider config checks + setup hints
│
├── core/
│   ├── ingestion/
│   │   ├── loader.py             # PDF / DOCX / TXT → Document objects
│   │   └── chunker.py            # RecursiveCharacterTextSplitter wrapper
│   │
│   ├── embeddings/
│   │   ├── base.py               # BaseEmbeddingProvider (ABC)
│   │   ├── openai_embeddings.py  # text-embedding-3-small
│   │   ├── gemini_embeddings.py  # text-embedding-004
│   │   ├── ollama_embeddings.py  # nomic-embed-text
│   │   └── factory.py           # get_embedding_provider()
│   │
│   ├── vectorstore/
│   │   └── store.py             # FAISS wrapper with save/load
│   │
│   ├── retrieval/
│   │   └── retriever.py         # Retriever builder + doc formatter
│   │
│   ├── llm/
│   │   ├── base.py              # BaseLLMProvider (ABC)
│   │   ├── openai_provider.py
│   │   ├── gemini_provider.py
│   │   ├── ollama_provider.py
│   │   └── factory.py          # get_llm_provider()
│   │
│   └── rag/
│       └── pipeline.py          # RAGPipeline + RAGResponse
│
├── utils/
│   └── helpers.py               # Logger setup + shared utilities
│
├── data/uploads/                # Uploaded files (gitignored)
├── .env.example                 # Environment variable template
├── requirements.txt
└── README.md
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| UI | Streamlit |
| Orchestration | LangChain |
| LLM Providers | OpenAI (`gpt-4o-mini`), Google Gemini (`gemini-1.5-flash`), Ollama |
| Embeddings | OpenAI (`text-embedding-3-small`), Gemini (`text-embedding-004`), Ollama (`nomic-embed-text`) |
| Vector Store | FAISS (CPU) |
| Document Parsing | pypdf, python-docx |
| Config | python-dotenv |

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

# Activate
source .venv/bin/activate       # macOS / Linux
.venv\Scripts\activate          # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

```bash
cp .env.example .env
```

Open `.env` and fill in the credentials for the provider(s) you want to use. You only need to configure the providers you actually plan to use — see the [Provider Notes](#provider-notes) section below.

### 5. Run the app

```bash
streamlit run app/main.py
```

---

## Environment Variables

| Variable | Description | Default |
|---|---|---|
| `LLM_PROVIDER` | Active LLM provider (`openai` / `gemini` / `ollama`) | `openai` |
| `OPENAI_API_KEY` | OpenAI API key | — |
| `OPENAI_MODEL` | OpenAI model name | `gpt-4o-mini` |
| `GOOGLE_API_KEY` | Google Gemini API key | — |
| `GEMINI_MODEL` | Gemini model name | `gemini-1.5-flash` |
| `OLLAMA_BASE_URL` | Ollama local server URL | `http://localhost:11434` |
| `OLLAMA_MODEL` | Ollama model name | `llama3.2` |
| `EMBEDDING_PROVIDER` | Embedding provider (`openai` / `gemini` / `ollama`) | `openai` |
| `CHUNK_SIZE` | Characters per document chunk | `1000` |
| `CHUNK_OVERLAP` | Overlap between consecutive chunks | `200` |
| `MAX_RETRIEVAL_DOCS` | Chunks retrieved per query | `4` |

---

## Provider Notes

### OpenAI
1. Get an API key at [platform.openai.com](https://platform.openai.com) → API Keys
2. Set `OPENAI_API_KEY=sk-...` in `.env`
3. Default model is `gpt-4o-mini` — change `OPENAI_MODEL` for a different model

### Google Gemini
1. Get an API key at [aistudio.google.com](https://aistudio.google.com) → Get API key
2. Set `GOOGLE_API_KEY=...` in `.env`

### Ollama (fully local, no API key)
1. Install Ollama: [ollama.com](https://ollama.com)
2. Start the server: `ollama serve`
3. Pull the models you need:
   ```bash
   ollama pull llama3.2          # LLM
   ollama pull nomic-embed-text  # embeddings
   ```
4. No API key needed — the app connects to `http://localhost:11434` by default

---

## Future Improvements

- [ ] Chroma vector store as a persistent alternative to FAISS
- [ ] Streaming LLM responses in the UI
- [ ] Multi-document management (view, remove individual files)
- [ ] Conversation memory / multi-turn context
- [ ] Reranking layer for more precise retrieval
- [ ] Docker deployment with `docker-compose`
- [ ] Cloud storage integration for uploaded files
- [ ] REST API layer (FastAPI) for headless use
- [ ] Authentication and per-user document isolation

---

## License

MIT — see [LICENSE](LICENSE) for details.
