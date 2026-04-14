"""
core/ingestion/loader.py

Document loading pipeline.

Accepts file paths for PDF, DOCX, DOC, and TXT files and returns a list
of LangChain Document objects. Each Document carries the text content of
one page (or the whole file for TXT) plus source metadata.

The UI layer is responsible for saving uploaded files to disk first.
This module only works with file paths — it has no Streamlit dependency.
"""

import os
from pathlib import Path

from langchain_community.document_loaders import (
    Docx2txtLoader,
    PyPDFLoader,
    TextLoader,
)
from langchain_core.documents import Document

from utils.helpers import logger

# Map of lowercase file extension → loader class
_LOADER_MAP = {
    ".pdf": PyPDFLoader,
    ".docx": Docx2txtLoader,
    ".doc": Docx2txtLoader,
    ".txt": TextLoader,
}

SUPPORTED_EXTENSIONS: list[str] = list(_LOADER_MAP.keys())


def load_document(file_path: str) -> list[Document]:
    """
    Load a single document from disk and return its pages as Documents.

    Args:
        file_path: Absolute path to the file to load.

    Returns:
        A list of LangChain Document objects. PDF files produce one
        Document per page; DOCX and TXT produce one Document for the
        whole file.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file extension is not supported.
    """
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    extension = path.suffix.lower()

    if extension not in _LOADER_MAP:
        supported = ", ".join(SUPPORTED_EXTENSIONS)
        raise ValueError(
            f"Unsupported file type: '{extension}'. "
            f"Supported types: {supported}"
        )

    loader_class = _LOADER_MAP[extension]
    logger.info("Loading document: %s (type: %s)", path.name, extension)

    loader = loader_class(str(path))
    documents = loader.load()

    logger.info(
        "Loaded %d page(s) from '%s'", len(documents), path.name
    )
    return documents


def load_documents(file_paths: list[str]) -> list[Document]:
    """
    Load multiple documents and return all pages as a flat list.

    Skips files that fail to load (logs the error) so one bad file
    does not abort the entire batch.

    Args:
        file_paths: List of absolute paths to load.

    Returns:
        Flat list of all Document objects across all files.
    """
    all_documents: list[Document] = []

    for file_path in file_paths:
        try:
            docs = load_document(file_path)
            all_documents.extend(docs)
        except (FileNotFoundError, ValueError) as e:
            logger.error("Skipping file '%s': %s", file_path, e)

    logger.info(
        "Total pages loaded across %d file(s): %d",
        len(file_paths),
        len(all_documents),
    )
    return all_documents


def save_uploaded_file(uploaded_file, upload_dir: str) -> str:
    """
    Save a Streamlit UploadedFile object to disk and return its path.

    This is the bridge between the Streamlit UI layer and the file-path-
    based loader. Called by the UI before passing paths to load_document().

    Args:
        uploaded_file: A Streamlit UploadedFile object (file-like).
        upload_dir: Directory where the file should be saved.

    Returns:
        Absolute path to the saved file.
    """
    os.makedirs(upload_dir, exist_ok=True)
    file_path = os.path.join(upload_dir, uploaded_file.name)

    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    logger.info("Saved uploaded file to: %s", file_path)
    return file_path
