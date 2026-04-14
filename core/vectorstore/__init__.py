"""
core/vectorstore

FAISS vector store package.

Public API:
    from core.vectorstore import VectorStore, build_vectorstore
"""

from core.vectorstore.store import VectorStore, build_vectorstore

__all__ = ["VectorStore", "build_vectorstore"]
