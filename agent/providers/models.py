"""LangChain model factory — returns a BaseChatModel for the configured provider."""

import os

from langchain_core.language_models import BaseChatModel


def create_model(name: str | None = None) -> BaseChatModel:
    """Return a LangChain chat model for the given provider.

    Provider is resolved in order:
      1. The ``name`` argument (if given).
      2. The ``LLM_PROVIDER`` environment variable.
      3. ``"gemini"`` as the default fallback.

    Supported providers: ``"gemini"``, ``"ollama"``
    """
    provider = (name or os.getenv("LLM_PROVIDER", "gemini")).lower().strip()

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "GEMINI_API_KEY not set. Add it to your .env file."
            )
        return ChatGoogleGenerativeAI(
            model=os.getenv("GEMINI_MODEL", "gemini-1.5-flash"),
            google_api_key=api_key,
        )

    if provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=os.getenv("OLLAMA_MODEL", "llama3.1"),
            base_url=os.getenv("OLLAMA_HOST", "http://localhost:11434"),
        )

    raise ValueError(
        f"Unknown provider {provider!r}. Supported: gemini, ollama"
    )
