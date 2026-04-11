"""Core research agent — builds the LangGraph and runs it."""

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage

from .graph import build_graph
from .providers.models import create_model

load_dotenv()


class ResearchAgent:
    """Provider-agnostic research agent backed by a LangGraph ReAct loop.

    The active provider is selected via the ``LLM_PROVIDER`` environment
    variable (``"gemini"`` or ``"ollama"``).  Defaults to ``"gemini"``.

    You can also pass ``provider`` explicitly:

        agent = ResearchAgent(provider="ollama")
    """

    def __init__(self, provider: str | None = None) -> None:
        model = create_model(provider)
        self._graph = build_graph(model)

    def research(self, query: str, verbose: bool = True) -> str:
        """Run the research agent on a user query.

        Streams the graph so tool calls are printed as they happen (when
        verbose=True), then returns the final answer text.

        Args:
            query: The research question or topic.
            verbose: Whether to print tool-call progress to stdout.

        Returns:
            The agent's final text response.
        """
        inputs = {"messages": [HumanMessage(content=query)]}
        last_ai_message = None

        # stream(stream_mode="updates") yields one dict per node execution:
        # {"agent": {"messages": [AIMessage(...)]}}  or
        # {"tools": {"messages": [ToolMessage(...), ...]}}
        for chunk in self._graph.stream(inputs, stream_mode="updates"):
            for node, update in chunk.items():
                messages = update.get("messages", [])

                if node == "agent" and messages:
                    last_ai_message = messages[-1]
                    # Print what the agent decided to call (before tools run)
                    if verbose and getattr(last_ai_message, "tool_calls", None):
                        for tc in last_ai_message.tool_calls:
                            args_str = ", ".join(
                                f"{k}={v!r}" for k, v in tc["args"].items()
                            )
                            print(f"\n[tool] {tc['name']}({args_str})")

                elif node == "tools" and verbose:
                    # Print what each tool returned
                    for msg in messages:
                        preview = str(msg.content)[:120].replace("\n", " ")
                        print(f"       → {preview}")

        return last_ai_message.content if last_ai_message else ""
