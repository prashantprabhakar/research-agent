"""LLM provider factory for the research agent."""

import os

from .base import BaseProvider
from .gemini import GeminiProvider
from .ollama_provider import OllamaProvider

_PROVIDERS = {
    "gemini": GeminiProvider,
    "ollama": OllamaProvider,
}


def create_provider(name: str | None = None) -> BaseProvider:
    """Instantiate the configured LLM provider.

    The provider is resolved in this order:
      1. The ``name`` argument (if given).
      2. The ``LLM_PROVIDER`` environment variable.
      3. ``"gemini"`` as the default fallback.

    Args:
        name: Optional explicit provider name (``"gemini"`` or ``"ollama"``).

    Returns:
        An initialised :class:`BaseProvider` instance.

    Raises:
        ValueError: If the provider name is not recognised.
    """
    provider_name = (name or os.getenv("LLM_PROVIDER", "gemini")).lower().strip()
    cls = _PROVIDERS.get(provider_name)
    if cls is None:
        supported = ", ".join(sorted(_PROVIDERS))
        raise ValueError(
            f"Unknown provider {provider_name!r}. Supported: {supported}"
        )
    return cls()


__all__ = ["BaseProvider", "create_provider"]
