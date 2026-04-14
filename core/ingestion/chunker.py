"""
core/ingestion/chunker.py

Text chunking pipeline.

Splits loaded Documents into smaller, overlapping chunks suitable for
embedding and vector search. Smaller chunks give the retriever more
precise matches; overlap prevents a relevant sentence from being split
across two chunks and missed entirely.

Uses LangChain's RecursiveCharacterTextSplitter — the recommended default
for most RAG use cases. It tries to split on natural boundaries
(paragraphs, sentences, words) before falling back to character splits.
"""

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config.settings as settings
from utils.helpers import logger


def chunk_documents(
    documents: list[Document],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[Document]:
    """
    Split a list of Documents into smaller chunks.

    Each output chunk inherits the metadata of its parent Document
    (e.g. source file name, page number) so the retriever can later
    attribute answers back to their original source.

    Args:
        documents:     List of Documents to split (from the loader).
        chunk_size:    Max characters per chunk. Defaults to CHUNK_SIZE
                       from settings.
        chunk_overlap: Characters of overlap between consecutive chunks.
                       Defaults to CHUNK_OVERLAP from settings.

    Returns:
        List of chunked Document objects with source metadata preserved.

    Raises:
        ValueError: If the input document list is empty.
    """
    if not documents:
        raise ValueError(
            "No documents provided to chunk. "
            "Ensure documents were loaded successfully before chunking."
        )

    size = chunk_size or settings.CHUNK_SIZE
    overlap = chunk_overlap or settings.CHUNK_OVERLAP

    logger.info(
        "Chunking %d document page(s) — chunk_size=%d, chunk_overlap=%d",
        len(documents),
        size,
        overlap,
    )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size,
        chunk_overlap=overlap,
        # These separators are tried in order — paragraph → sentence → word → char
        separators=["\n\n", "\n", " ", ""],
        length_function=len,
    )

    chunks = splitter.split_documents(documents)

    logger.info(
        "Produced %d chunk(s) from %d page(s)",
        len(chunks),
        len(documents),
    )
    return chunks


def get_chunk_stats(chunks: list[Document]) -> dict:
    """
    Return basic statistics about a list of chunks.

    Useful for debugging and displaying info in the UI after processing.

    Args:
        chunks: List of chunked Documents.

    Returns:
        Dict with keys: total_chunks, avg_chunk_length, min_length, max_length.
    """
    if not chunks:
        return {
            "total_chunks": 0,
            "avg_chunk_length": 0,
            "min_length": 0,
            "max_length": 0,
        }

    lengths = [len(chunk.page_content) for chunk in chunks]
    return {
        "total_chunks": len(chunks),
        "avg_chunk_length": int(sum(lengths) / len(lengths)),
        "min_length": min(lengths),
        "max_length": max(lengths),
    }
