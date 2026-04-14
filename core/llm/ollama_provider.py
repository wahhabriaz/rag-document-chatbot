"""
core/llm/ollama_provider.py

Ollama LLM provider implementation.

Ollama runs locally — no API key needed. Requires the Ollama server to be
running at the configured base URL (default: http://localhost:11434).

Wraps LangChain's ChatOllama model.
"""

from langchain_ollama import ChatOllama

import config.settings as settings
from core.llm.base import BaseLLMProvider
from utils.helpers import logger


class OllamaProvider(BaseLLMProvider):
    """
    LLM provider backed by a locally running Ollama server.

    Configuration (via .env):
        OLLAMA_BASE_URL  — optional, defaults to http://localhost:11434
        OLLAMA_MODEL     — optional, defaults to llama3.2

    Note:
        The Ollama server must be running and the chosen model must be
        pulled before use. Run: `ollama pull llama3.2`
    """

    def validate_config(self) -> None:
        """
        Validate Ollama configuration.

        Ollama requires no API key, but we check that a model name is set.
        Connection errors will surface at inference time with a clear message.
        """
        if not settings.OLLAMA_MODEL:
            raise ValueError(
                "Ollama model name is missing. "
                "Set OLLAMA_MODEL in your .env file (e.g. llama3.2)."
            )

    def get_llm(self) -> ChatOllama:
        """
        Return a configured ChatOllama instance.

        Returns:
            ChatOllama: Ready-to-use LangChain chat model.
        """
        self.validate_config()
        logger.info(
            "Initializing Ollama provider — model: %s, base_url: %s",
            settings.OLLAMA_MODEL,
            settings.OLLAMA_BASE_URL,
        )

        return ChatOllama(
            model=settings.OLLAMA_MODEL,
            base_url=settings.OLLAMA_BASE_URL,
            temperature=0,
        )
