"""
core/embeddings/openai_embeddings.py

OpenAI embedding provider implementation.

Uses the text-embedding-3-small model by default — it is fast, cheap,
and performs well for RAG retrieval tasks. text-embedding-3-large is
available if higher accuracy is needed.
"""

from langchain_openai import OpenAIEmbeddings

import config.settings as settings
from core.embeddings.base import BaseEmbeddingProvider
from utils.helpers import logger

# Default embedding model — good balance of cost and quality for RAG
_DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"


class OpenAIEmbeddingProvider(BaseEmbeddingProvider):
    """
    Embedding provider backed by OpenAI's text embedding models.

    Configuration (via .env):
        OPENAI_API_KEY  — required
    """

    def validate_config(self) -> None:
        """Raise ValueError if the OpenAI API key is missing."""
        if not settings.OPENAI_API_KEY:
            raise ValueError(
                "OpenAI API key is missing. "
                "Set OPENAI_API_KEY in your .env file."
            )

    def get_embeddings(self) -> OpenAIEmbeddings:
        """
        Return a configured OpenAIEmbeddings instance.

        Returns:
            OpenAIEmbeddings: Ready-to-use LangChain embeddings object.
        """
        self.validate_config()
        logger.info(
            "Initializing OpenAI embeddings with model: %s",
            _DEFAULT_EMBEDDING_MODEL,
        )

        return OpenAIEmbeddings(
            model=_DEFAULT_EMBEDDING_MODEL,
            api_key=settings.OPENAI_API_KEY,
        )
