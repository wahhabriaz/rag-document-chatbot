"""
core/retrieval/retriever.py

Retriever construction and document formatting utilities.

Keeps retrieval concerns separate from the RAG chain logic. Right now
it is intentionally thin — it delegates to VectorStore. Its value is
as the right place to add re-ranking, metadata filtering, or hybrid
search later without touching the RAG pipeline.
"""

from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStoreRetriever

from core.vectorstore.store import VectorStore
import config.settings as settings
from utils.helpers import logger


def build_retriever(
    vector_store: VectorStore,
    k: int | None = None,
) -> VectorStoreRetriever:
    """
    Build a retriever from a vector store.

    Args:
        vector_store: A built VectorStore instance.
        k:            Number of chunks to retrieve per query.
                      Defaults to MAX_RETRIEVAL_DOCS from settings.

    Returns:
        A configured LangChain VectorStoreRetriever.
    """
    num_docs = k or settings.MAX_RETRIEVAL_DOCS
    logger.info("Building retriever with top_k=%d", num_docs)
    return vector_store.as_retriever(k=num_docs)


def format_docs(documents: list[Document]) -> str:
    """
    Format a list of retrieved Documents into a single context string
    for injection into the prompt.

    Each chunk is separated by a divider so the LLM can distinguish
    between different source passages.

    Args:
        documents: Retrieved Document chunks.

    Returns:
        A formatted string of all chunk contents.
    """
    if not documents:
        return "No relevant context found."

    sections = []
    for i, doc in enumerate(documents, start=1):
        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", "")
        location = f"{source}, page {page + 1}" if page != "" else source
        sections.append(
            f"[Source {i}: {location}]\n{doc.page_content.strip()}"
        )

    return "\n\n---\n\n".join(sections)
