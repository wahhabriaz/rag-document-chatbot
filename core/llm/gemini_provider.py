"""
core/llm/gemini_provider.py

Google Gemini LLM provider implementation.

Reads credentials from environment variables via config/settings.py.
Wraps LangChain's ChatGoogleGenerativeAI model.
"""

from langchain_google_genai import ChatGoogleGenerativeAI

import config.settings as settings
from core.llm.base import BaseLLMProvider
from utils.helpers import logger


class GeminiProvider(BaseLLMProvider):
    """
    LLM provider backed by Google Gemini models (e.g. gemini-1.5-flash).

    Configuration (via .env):
        GOOGLE_API_KEY  — required
        GEMINI_MODEL    — optional, defaults to gemini-1.5-flash
    """

    def validate_config(self) -> None:
        """Raise ValueError if the Google API key is missing."""
        if not settings.GOOGLE_API_KEY:
            raise ValueError(
                "Google API key is missing. "
                "Set GOOGLE_API_KEY in your .env file."
            )

    def get_llm(self) -> ChatGoogleGenerativeAI:
        """
        Return a configured ChatGoogleGenerativeAI instance.

        Returns:
            ChatGoogleGenerativeAI: Ready-to-use LangChain chat model.
        """
        self.validate_config()
        logger.info("Initializing Gemini provider with model: %s", settings.GEMINI_MODEL)

        return ChatGoogleGenerativeAI(
            model=settings.GEMINI_MODEL,
            google_api_key=settings.GOOGLE_API_KEY,
            temperature=0,
        )
