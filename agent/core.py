"""Core research agent — builds the LangGraph and runs it."""

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver

from .graph import build_graph
from .providers.models import create_model

load_dotenv()


class ResearchAgent:
    """Provider-agnostic research agent backed by a LangGraph ReAct loop.

    The active provider is selected via the ``LLM_PROVIDER`` environment
    variable (``"gemini"`` or ``"ollama"``).  Defaults to ``"gemini"``.

    You can also pass ``provider`` explicitly:

        agent = ResearchAgent(provider="ollama")

    Multi-turn memory:
        Each agent instance holds an in-process MemorySaver. Calls to
        .research() that share the same thread_id accumulate conversation
        history — the agent remembers what it already researched in the
        session.

        In production, swap MemorySaver for SqliteSaver / PostgresSaver so
        memory persists across process restarts and multiple workers.
    """

    def __init__(self, provider: str | None = None) -> None:
        model = create_model(provider)
        # MemorySaver stores checkpoints in a dict in memory.
        # Each unique thread_id gets its own isolated conversation history.
        self._memory = MemorySaver()
        self._graph = build_graph(model, checkpointer=self._memory)

    def research(self, query: str, verbose: bool = True, thread_id: str = "default") -> str:
        """Run the research agent on a user query.

        Streams the graph so tool calls are printed as they happen (when
        verbose=True), then returns the final answer text.

        Args:
            query: The research question or topic.
            verbose: Whether to print tool-call progress to stdout.
            thread_id: Conversation thread identifier. Calls sharing the same
                       thread_id share message history — enabling follow-up
                       questions that build on prior research.

        Returns:
            The agent's final text response.
        """
        inputs = {"messages": [HumanMessage(content=query)]}

        # The config dict is how LangGraph routes state to the right thread.
        # "configurable" is the standard key; "thread_id" scopes the checkpoint.
        config = {"configurable": {"thread_id": thread_id}}

        last_ai_message = None

        # stream(stream_mode="updates") yields one dict per node execution:
        # {"agent": {"messages": [AIMessage(...)]}}  or
        # {"tools": {"messages": [ToolMessage(...), ...]}}
        for chunk in self._graph.stream(inputs, config=config, stream_mode="updates"):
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
