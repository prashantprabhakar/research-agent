"""Core research agent — thin wrapper that delegates to a configured provider."""

from dotenv import load_dotenv

from .providers import create_provider

load_dotenv()


class ResearchAgent:
    """Provider-agnostic research agent.

    The active provider is selected via the ``LLM_PROVIDER`` environment
    variable (``"gemini"`` or ``"ollama"``).  Defaults to ``"gemini"``.

    You can also pass ``provider`` explicitly to override the env var:

        agent = ResearchAgent(provider="ollama")
    """

    def __init__(self, provider: str | None = None) -> None:
        self._provider = create_provider(provider)

    def research(self, query: str, verbose: bool = True) -> str:
        """Run the research agent on a user query.

        Args:
            query: The research question or topic.
            verbose: Whether to print tool-call progress to stdout.

        Returns:
            The agent's final text response.
        """
        return self._provider.research(query, verbose)
