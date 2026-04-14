"""
core/llm/factory.py

Factory function for LLM provider instantiation.

This is the single entry point the rest of the application uses to get an
LLM provider. Callers pass a provider name (string) and receive a fully
configured BaseLLMProvider instance — they never import concrete providers
directly.

Usage:
    from core.llm.factory import get_llm_provider

    provider = get_llm_provider("openai")
    llm = provider.get_llm()
"""

import config.settings as settings
from core.llm.base import BaseLLMProvider
from core.llm.gemini_provider import GeminiProvider
from core.llm.ollama_provider import OllamaProvider
from core.llm.openai_provider import OpenAIProvider

# Registry maps provider name strings to their concrete classes.
# Adding a new provider only requires adding an entry here.
_PROVIDER_REGISTRY: dict[str, type[BaseLLMProvider]] = {
    "openai": OpenAIProvider,
    "gemini": GeminiProvider,
    "ollama": OllamaProvider,
}


def get_llm_provider(provider_name: str | None = None) -> BaseLLMProvider:
    """
    Return an instantiated LLM provider for the given name.

    Args:
        provider_name: One of "openai", "gemini", or "ollama".
                       If None, falls back to the LLM_PROVIDER env variable.

    Returns:
        A concrete BaseLLMProvider instance ready to call .get_llm() on.

    Raises:
        ValueError: If the provider name is not recognised.
    """
    name = (provider_name or settings.LLM_PROVIDER).lower().strip()

    if name not in _PROVIDER_REGISTRY:
        supported = ", ".join(_PROVIDER_REGISTRY.keys())
        raise ValueError(
            f"Unknown LLM provider: '{name}'. "
            f"Supported providers are: {supported}."
        )

    provider_class = _PROVIDER_REGISTRY[name]
    return provider_class()


def list_supported_providers() -> list[str]:
    """Return the list of registered provider names."""
    return list(_PROVIDER_REGISTRY.keys())
