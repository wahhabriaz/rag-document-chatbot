"""
core/llm/base.py

Abstract base class for all LLM providers.

Every provider must implement two methods:
  - validate_config(): check that required credentials exist, raise if not
  - get_llm(): return a configured LangChain chat model instance

The rest of the application only ever calls these two methods, which means
swapping providers requires zero changes outside this package.
"""

from abc import ABC, abstractmethod

from langchain_core.language_models.chat_models import BaseChatModel


class BaseLLMProvider(ABC):
    """
    Common interface for all LLM provider implementations.

    Concrete subclasses wrap a specific LLM SDK (OpenAI, Gemini, Ollama)
    and expose a uniform API to the rest of the application.
    """

    @abstractmethod
    def validate_config(self) -> None:
        """
        Validate that all required configuration values are present.

        Raises:
            ValueError: If a required API key or setting is missing.
        """
        ...

    @abstractmethod
    def get_llm(self) -> BaseChatModel:
        """
        Build and return a configured LangChain chat model instance.

        Returns:
            A LangChain-compatible chat model ready for invocation.

        Raises:
            ValueError: If configuration is invalid (delegates to validate_config).
        """
        ...
