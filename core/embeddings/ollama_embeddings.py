"""
core/embeddings/ollama_embeddings.py

Ollama embedding provider implementation.

Runs fully locally — no API key required. The embedding model is pulled
from the same Ollama server used for the LLM. nomic-embed-text is the
recommended default: it is small, fast, and purpose-built for embeddings.

Prerequisites:
    ollama pull nomic-embed-text
"""

from langchain_ollama import OllamaEmbeddings

import config.settings as settings
from core.embeddings.base import BaseEmbeddingProvider
from utils.helpers import logger

# Dedicated embedding model — lighter than a full chat model
_DEFAULT_EMBEDDING_MODEL = "nomic-embed-text"


class OllamaEmbeddingProvider(BaseEmbeddingProvider):
    """
    Embedding provider backed by a locally running Ollama server.

    Configuration (via .env):
        OLLAMA_BASE_URL  — optional, defaults to http://localhost:11434

    Note:
        Pull the embedding model first: `ollama pull nomic-embed-text`
    """

    def validate_config(self) -> None:
        """
        Validate Ollama embedding configuration.

        No API key needed. We verify the base URL is set.
        Connection errors will surface at inference time.
        """
        if not settings.OLLAMA_BASE_URL:
            raise ValueError(
                "Ollama base URL is missing. "
                "Set OLLAMA_BASE_URL in your .env file (e.g. http://localhost:11434)."
            )

    def get_embeddings(self) -> OllamaEmbeddings:
        """
        Return a configured OllamaEmbeddings instance.

        Returns:
            OllamaEmbeddings: Ready-to-use LangChain embeddings object.
        """
        self.validate_config()
        logger.info(
            "Initializing Ollama embeddings — model: %s, base_url: %s",
            _DEFAULT_EMBEDDING_MODEL,
            settings.OLLAMA_BASE_URL,
        )

        return OllamaEmbeddings(
            model=_DEFAULT_EMBEDDING_MODEL,
            base_url=settings.OLLAMA_BASE_URL,
        )
