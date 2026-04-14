"""
core/embeddings/factory.py

Factory function for embedding provider instantiation.

Mirrors the pattern in core/llm/factory.py — the rest of the application
calls get_embedding_provider() and never imports concrete classes directly.

Usage:
    from core.embeddings.factory import get_embedding_provider

    provider = get_embedding_provider("openai")
    embeddings = provider.get_embeddings()
"""

import config.settings as settings
from core.embeddings.base import BaseEmbeddingProvider
from core.embeddings.gemini_embeddings import GeminiEmbeddingProvider
from core.embeddings.ollama_embeddings import OllamaEmbeddingProvider
from core.embeddings.openai_embeddings import OpenAIEmbeddingProvider

# Registry maps provider name strings to their concrete classes.
# Adding a new embedding provider only requires adding an entry here.
_PROVIDER_REGISTRY: dict[str, type[BaseEmbeddingProvider]] = {
    "openai": OpenAIEmbeddingProvider,
    "gemini": GeminiEmbeddingProvider,
    "ollama": OllamaEmbeddingProvider,
}


def get_embedding_provider(provider_name: str | None = None) -> BaseEmbeddingProvider:
    """
    Return an instantiated embedding provider for the given name.

    Args:
        provider_name: One of "openai", "gemini", or "ollama".
                       If None, falls back to the EMBEDDING_PROVIDER env variable.

    Returns:
        A concrete BaseEmbeddingProvider instance ready to call
        .get_embeddings() on.

    Raises:
        ValueError: If the provider name is not recognised.
    """
    name = (provider_name or settings.EMBEDDING_PROVIDER).lower().strip()

    if name not in _PROVIDER_REGISTRY:
        supported = ", ".join(_PROVIDER_REGISTRY.keys())
        raise ValueError(
            f"Unknown embedding provider: '{name}'. "
            f"Supported providers are: {supported}."
        )

    provider_class = _PROVIDER_REGISTRY[name]
    return provider_class()


def list_supported_providers() -> list[str]:
    """Return the list of registered embedding provider names."""
    return list(_PROVIDER_REGISTRY.keys())
