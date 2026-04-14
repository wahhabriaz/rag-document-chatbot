"""
utils/helpers.py

Shared utility functions and application-wide logging setup.
Import the logger from here in any module that needs it.
"""

import logging
import os
import sys


def setup_logger(name: str = "rag_chatbot") -> logging.Logger:
    """
    Create and configure a logger with a consistent format.

    Args:
        name: Logger name. Defaults to the app root logger name.

    Returns:
        A configured Logger instance.
    """
    logger = logging.getLogger(name)

    if logger.handlers:
        # Avoid adding duplicate handlers if called multiple times
        return logger

    logger.setLevel(logging.INFO)

    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(logging.INFO)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)

    return logger


def ensure_directory(path: str) -> None:
    """
    Create a directory (and any missing parents) if it does not already exist.

    Args:
        path: Absolute or relative path to the directory.
    """
    os.makedirs(path, exist_ok=True)


# Module-level logger — other modules can do:
#   from utils.helpers import logger
logger = setup_logger()
