"""
core/embeddings/base.py

Abstract base class for all embedding providers.

Every provider must implement two methods:
  - validate_config(): check that required credentials exist, raise if not
  - get_embeddings(): return a configured LangChain embeddings instance

The vector store and retrieval layers only ever call these two methods,
keeping them fully decoupled from the specific embedding backend in use.
"""

from abc import ABC, abstractmethod

from langchain_core.embeddings import Embeddings


class BaseEmbeddingProvider(ABC):
    """
    Common interface for all embedding provider implementations.

    Concrete subclasses wrap a specific embeddings SDK (OpenAI, Gemini,
    Ollama) and expose a uniform API to the rest of the application.
    """

    @abstractmethod
    def validate_config(self) -> None:
        """
        Validate that all required configuration values are present.

        Raises:
            ValueError: If a required API key or setting is missing.
        """
        ...

    @abstractmethod
    def get_embeddings(self) -> Embeddings:
        """
        Build and return a configured LangChain embeddings instance.

        Returns:
            A LangChain-compatible Embeddings object ready for use with
            a vector store.

        Raises:
            ValueError: If configuration is invalid (delegates to validate_config).
        """
        ...
