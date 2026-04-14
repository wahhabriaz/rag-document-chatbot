"""
config/settings.py

Central configuration module. Loads all environment variables and exposes
them as typed, named constants for use throughout the application.

All other modules should import from here rather than reading os.environ
directly. This keeps configuration in one place and makes it easy to
audit what the app depends on.
"""

import os
from dotenv import load_dotenv

# Load .env file into environment variables (no-op if file doesn't exist)
load_dotenv()


# ── LLM Provider ─────────────────────────────────────────────────────────────

LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "openai").lower()

# OpenAI
OPENAI_API_KEY: str | None = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

# Google Gemini
GOOGLE_API_KEY: str | None = os.getenv("GOOGLE_API_KEY")
GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")

# Ollama
OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "qwen2.5:7b-instruct")


# ── Embedding Provider ────────────────────────────────────────────────────────

EMBEDDING_PROVIDER: str = os.getenv("EMBEDDING_PROVIDER", "openai").lower()


# ── RAG / Chunking Settings ───────────────────────────────────────────────────

CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "200"))
MAX_RETRIEVAL_DOCS: int = int(os.getenv("MAX_RETRIEVAL_DOCS", "4"))


# ── File Storage ─────────────────────────────────────────────────────────────

# Resolve paths relative to the project root (one level above this file)
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

UPLOAD_DIR: str = os.path.join(_PROJECT_ROOT, "data", "uploads")


# ── Supported Providers ───────────────────────────────────────────────────────

SUPPORTED_LLM_PROVIDERS: list[str] = ["openai", "gemini", "ollama"]
SUPPORTED_EMBEDDING_PROVIDERS: list[str] = ["openai", "gemini", "ollama"]
