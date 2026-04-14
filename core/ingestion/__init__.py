"""
core/ingestion

Document loading and chunking package.

Public API:
    from core.ingestion import load_documents, save_uploaded_file, chunk_documents, get_chunk_stats
"""

from core.ingestion.chunker import chunk_documents, get_chunk_stats
from core.ingestion.loader import (
    SUPPORTED_EXTENSIONS,
    load_document,
    load_documents,
    save_uploaded_file,
)

__all__ = [
    "load_document",
    "load_documents",
    "save_uploaded_file",
    "chunk_documents",
    "get_chunk_stats",
    "SUPPORTED_EXTENSIONS",
]
