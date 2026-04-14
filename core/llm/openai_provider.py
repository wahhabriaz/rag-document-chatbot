"""
core/llm/openai_provider.py

OpenAI LLM provider implementation.

Reads credentials from environment variables via config/settings.py.
Wraps LangChain's ChatOpenAI model.
"""

from langchain_openai import ChatOpenAI

import config.settings as settings
from core.llm.base import BaseLLMProvider
from utils.helpers import logger


class OpenAIProvider(BaseLLMProvider):
    """
    LLM provider backed by OpenAI's chat models (e.g. gpt-4o-mini, gpt-4o).

    Configuration (via .env):
        OPENAI_API_KEY  — required
        OPENAI_MODEL    — optional, defaults to gpt-4o-mini
    """

    def validate_config(self) -> None:
        """Raise ValueError if the OpenAI API key is missing."""
        if not settings.OPENAI_API_KEY:
            raise ValueError(
                "OpenAI API key is missing. "
                "Set OPENAI_API_KEY in your .env file."
            )

    def get_llm(self) -> ChatOpenAI:
        """
        Return a configured ChatOpenAI instance.

        Returns:
            ChatOpenAI: Ready-to-use LangChain chat model.
        """
        self.validate_config()
        logger.info("Initializing OpenAI provider with model: %s", settings.OPENAI_MODEL)

        return ChatOpenAI(
            model=settings.OPENAI_MODEL,
            api_key=settings.OPENAI_API_KEY,
            temperature=0,  # deterministic responses for RAG
        )
