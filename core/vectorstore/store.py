"""
core/vectorstore/store.py

FAISS vector store wrapper.

Responsibilities:
  - Build a FAISS index from document chunks + embeddings
  - Expose a similarity search interface
  - Expose a LangChain Retriever for use in the RAG chain
  - Optionally save and reload the index to/from disk

FAISS is purely in-memory at runtime. The optional save/load methods
let you persist an index between sessions without reprocessing documents
every time the app restarts — useful for demo and portfolio purposes.
"""

import os

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStoreRetriever

import config.settings as settings
from utils.helpers import logger


class VectorStore:
    """
    Thin wrapper around a LangChain FAISS index.

    Keeps the rest of the application decoupled from the FAISS API.
    If you ever want to swap FAISS for Chroma, only this class changes.

    Usage:
        store = VectorStore.from_documents(chunks, embeddings)
        retriever = store.as_retriever()
        results = store.similarity_search("what is RAG?")
    """

    def __init__(self, index: FAISS) -> None:
        """
        Wrap an existing FAISS index.

        Args:
            index: A built LangChain FAISS instance.
        """
        self._index = index

    # ── Construction ─────────────────────────────────────────────────────────

    @classmethod
    def from_documents(
        cls,
        chunks: list[Document],
        embeddings: Embeddings,
    ) -> "VectorStore":
        """
        Build a FAISS index from a list of document chunks.

        This is the primary way to create a VectorStore in the app.
        Embeddings are generated here — this step calls the embedding API.

        Args:
            chunks:     Chunked Documents from the ingestion pipeline.
            embeddings: A configured LangChain Embeddings instance.

        Returns:
            A VectorStore wrapping the built FAISS index.

        Raises:
            ValueError: If chunks list is empty.
        """
        if not chunks:
            raise ValueError(
                "Cannot build a vector store from an empty chunk list. "
                "Ensure documents were loaded and chunked successfully."
            )

        logger.info(
            "Building FAISS index from %d chunk(s)...", len(chunks)
        )

        index = FAISS.from_documents(chunks, embeddings)

        logger.info("FAISS index built successfully.")
        return cls(index)

    # ── Retrieval ─────────────────────────────────────────────────────────────

    def as_retriever(self, k: int | None = None) -> VectorStoreRetriever:
        """
        Return a LangChain VectorStoreRetriever for use in RAG chains.

        Args:
            k: Number of chunks to retrieve per query. Defaults to
               MAX_RETRIEVAL_DOCS from settings.

        Returns:
            A configured VectorStoreRetriever.
        """
        num_docs = k or settings.MAX_RETRIEVAL_DOCS
        logger.info("Creating retriever — top_k=%d", num_docs)

        return self._index.as_retriever(
            search_type="similarity",
            search_kwargs={"k": num_docs},
        )

    def similarity_search(
        self,
        query: str,
        k: int | None = None,
    ) -> list[Document]:
        """
        Run a direct similarity search against the index.

        Useful for debugging or displaying source chunks in the UI
        outside of a LangChain chain.

        Args:
            query: The search query string.
            k:     Number of results to return. Defaults to MAX_RETRIEVAL_DOCS.

        Returns:
            List of the most relevant Document chunks.
        """
        num_docs = k or settings.MAX_RETRIEVAL_DOCS
        return self._index.similarity_search(query, k=num_docs)

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, directory: str) -> None:
        """
        Persist the FAISS index to disk.

        Saves two files into the given directory:
          - index.faiss  (the vector index)
          - index.pkl    (the document store metadata)

        Args:
            directory: Path to the directory where the index is saved.
                       Created automatically if it does not exist.
        """
        os.makedirs(directory, exist_ok=True)
        self._index.save_local(directory)
        logger.info("FAISS index saved to: %s", directory)

    @classmethod
    def load(cls, directory: str, embeddings: Embeddings) -> "VectorStore":
        """
        Load a previously saved FAISS index from disk.

        Args:
            directory:  Path to the directory containing the saved index.
            embeddings: The same Embeddings instance used when the index
                        was originally built (must match dimensions).

        Returns:
            A VectorStore wrapping the loaded FAISS index.

        Raises:
            FileNotFoundError: If the directory or index files are missing.
        """
        if not os.path.exists(directory):
            raise FileNotFoundError(
                f"Vector store directory not found: '{directory}'. "
                "Process documents first to build the index."
            )

        logger.info("Loading FAISS index from: %s", directory)
        index = FAISS.load_local(
            directory,
            embeddings,
            allow_dangerous_deserialization=True,
        )
        logger.info("FAISS index loaded successfully.")
        return cls(index)


# ── Module-level convenience function ─────────────────────────────────────────

def build_vectorstore(
    chunks: list[Document],
    embeddings: Embeddings,
) -> VectorStore:
    """
    Convenience wrapper around VectorStore.from_documents().

    Preferred entry point for the RAG pipeline and UI layer.

    Args:
        chunks:     Chunked Documents from the ingestion pipeline.
        embeddings: A configured LangChain Embeddings instance.

    Returns:
        A ready-to-use VectorStore instance.
    """
    return VectorStore.from_documents(chunks, embeddings)
