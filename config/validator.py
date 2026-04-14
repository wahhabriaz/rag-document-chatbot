"""
config/validator.py

Provider configuration validator.

Checks whether each provider has all required environment variables and
returns structured status objects. The UI uses these to guide the user
toward correct setup before they attempt to process documents.

No network calls are made here — only environment variable checks.
"""

from dataclasses import dataclass, field

import config.settings as settings


@dataclass
class ProviderStatus:
    """
    Configuration status for a single provider.

    Attributes:
        provider:     Provider name (e.g. "openai").
        configured:   True if all required config is present.
        status_label: Short human-readable label for display.
        hint:         Setup instruction shown when not configured.
    """
    provider: str
    configured: bool
    status_label: str
    hint: str = field(default="")


# ── Per-provider check functions ──────────────────────────────────────────────

def _check_openai() -> ProviderStatus:
    if settings.OPENAI_API_KEY:
        return ProviderStatus(
            provider="openai",
            configured=True,
            status_label="Ready",
        )
    return ProviderStatus(
        provider="openai",
        configured=False,
        status_label="Missing API key",
        hint=(
            "Add `OPENAI_API_KEY=sk-...` to your `.env` file.\n"
            "Get a key at: platform.openai.com → API Keys"
        ),
    )


def _check_gemini() -> ProviderStatus:
    if settings.GOOGLE_API_KEY:
        return ProviderStatus(
            provider="gemini",
            configured=True,
            status_label="Ready",
        )
    return ProviderStatus(
        provider="gemini",
        configured=False,
        status_label="Missing API key",
        hint=(
            "Add `GOOGLE_API_KEY=...` to your `.env` file.\n"
            "Get a key at: aistudio.google.com → Get API key"
        ),
    )


def _check_ollama() -> ProviderStatus:
    # Ollama requires no API key — just a running server.
    # We treat it as always "configured"; connection errors surface at runtime.
    return ProviderStatus(
        provider="ollama",
        configured=True,
        status_label=f"Local  ({settings.OLLAMA_BASE_URL})",
        hint=(
            "Start the Ollama server: `ollama serve`\n"
            f"Then pull your model: `ollama pull {settings.OLLAMA_MODEL}`"
        ),
    )


# ── Registry ──────────────────────────────────────────────────────────────────

_CHECKS: dict[str, callable] = {
    "openai": _check_openai,
    "gemini": _check_gemini,
    "ollama": _check_ollama,
}


def check_provider(name: str) -> ProviderStatus:
    """
    Return the configuration status for any named provider.

    Works for both LLM and embedding providers — OpenAI and Gemini share
    the same API key regardless of which role they fill.

    Args:
        name: Provider name string ("openai", "gemini", or "ollama").

    Returns:
        A ProviderStatus with configuration state and setup guidance.
    """
    checker = _CHECKS.get(name.lower())
    if not checker:
        return ProviderStatus(
            provider=name,
            configured=False,
            status_label="Unknown provider",
            hint=f"'{name}' is not a recognised provider.",
        )
    return checker()


def get_all_statuses() -> dict[str, ProviderStatus]:
    """
    Return configuration status for every registered provider.

    Returns:
        Dict mapping provider name → ProviderStatus.
    """
    return {name: checker() for name, checker in _CHECKS.items()}
