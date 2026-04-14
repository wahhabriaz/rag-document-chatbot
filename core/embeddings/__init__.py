"""
core/embeddings

Embedding provider abstraction package.

Public API — everything else in the app imports from here:
    from core.embeddings import get_embedding_provider, list_supported_providers
"""

from core.embeddings.factory import get_embedding_provider, list_supported_providers

__all__ = ["get_embedding_provider", "list_supported_providers"]
