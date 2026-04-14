"""
core/llm

LLM provider abstraction package.

Public API — everything else in the app imports from here:
    from core.llm import get_llm_provider, list_supported_providers
"""

from core.llm.factory import get_llm_provider, list_supported_providers

__all__ = ["get_llm_provider", "list_supported_providers"]
