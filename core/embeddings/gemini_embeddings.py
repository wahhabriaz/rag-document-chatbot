"""
core/embeddings/gemini_embeddings.py

Google Gemini embedding provider implementation.

Uses the models/text-embedding-004 model — Google's latest general-purpose
embedding model, well-suited for semantic search and RAG retrieval.
"""

from langchain_google_genai import GoogleGenerativeAIEmbeddings

import config.settings as settings
from core.embeddings.base import BaseEmbeddingProvider
from utils.helpers import logger

# Current recommended Gemini embedding model
_DEFAULT_EMBEDDING_MODEL = "models/text-embedding-004"


class GeminiEmbeddingProvider(BaseEmbeddingProvider):
    """
    Embedding provider backed by Google's Gemini embedding models.

    Configuration (via .env):
        GOOGLE_API_KEY  — required
    """

    def validate_config(self) -> None:
        """Raise ValueError if the Google API key is missing."""
        if not settings.GOOGLE_API_KEY:
            raise ValueError(
                "Google API key is missing. "
                "Set GOOGLE_API_KEY in your .env file."
            )

    def get_embeddings(self) -> GoogleGenerativeAIEmbeddings:
        """
        Return a configured GoogleGenerativeAIEmbeddings instance.

        Returns:
            GoogleGenerativeAIEmbeddings: Ready-to-use LangChain embeddings object.
        """
        self.validate_config()
        logger.info(
            "Initializing Gemini embeddings with model: %s",
            _DEFAULT_EMBEDDING_MODEL,
        )

        return GoogleGenerativeAIEmbeddings(
            model=_DEFAULT_EMBEDDING_MODEL,
            google_api_key=settings.GOOGLE_API_KEY,
        )
