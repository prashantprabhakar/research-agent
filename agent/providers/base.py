"""Abstract base class for LLM providers."""

from abc import ABC, abstractmethod


class BaseProvider(ABC):
    """Common interface every LLM provider must implement."""

    @abstractmethod
    def research(self, query: str, verbose: bool = True) -> str:
        """Run the ReAct research loop and return the final answer.

        Args:
            query: The research question or topic.
            verbose: Whether to print tool-call progress to stdout.

        Returns:
            The agent's final text response.
        """

    # ------------------------------------------------------------------ #
    # Shared print helpers (used by all concrete providers)               #
    # ------------------------------------------------------------------ #

    def _print_tool_call(self, name: str, args: dict) -> None:
        arg_str = ", ".join(f"{k}={v!r}" for k, v in args.items())
        print(f"\n[tool] {name}({arg_str})")

    def _print_tool_result(self, name: str, result) -> None:
        if isinstance(result, list):
            preview = f"[{len(result)} items]"
        elif isinstance(result, str):
            preview = result[:120].replace("\n", " ")
        else:
            preview = str(result)[:120]
        print(f"       → {preview}")
