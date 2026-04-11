"""LangGraph ReAct agent graph for the research agent.

Graph structure:
    START → agent → (tools_condition) → tools → agent → ... → END

Nodes:
    agent — LLM call with tools bound. Decides what to do next.
    tools — Executes whichever tool the agent called.

The loop continues until the agent produces a response with no tool calls.

Checkpointing (multi-turn memory):
    Pass a checkpointer (e.g. MemorySaver) to build_graph() to enable
    conversation persistence across multiple .research() calls on the same
    thread_id. In production you'd swap MemorySaver for a database-backed
    checkpointer like SqliteSaver or PostgresSaver so state survives process
    restarts and scales across workers.
"""

from typing import Annotated

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, SystemMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from typing_extensions import TypedDict

from .prompts import SYSTEM_PROMPT
from .tools import export_to_pdf, fetch_page, list_saved_notes, save_notes, search_saved_notes, web_search

TOOLS = [web_search, fetch_page, save_notes, list_saved_notes, search_saved_notes, export_to_pdf]


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

class ResearchState(TypedDict):
    """The state passed between graph nodes.

    ``messages`` uses the ``add_messages`` reducer, which appends new messages
    rather than overwriting the list — this is how the conversation history
    grows across multiple agent/tool turns.
    """
    messages: Annotated[list[BaseMessage], add_messages]


# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------

def build_graph(model: BaseChatModel, checkpointer: BaseCheckpointSaver | None = None):
    """Compile and return the research agent graph.

    Args:
        model: Any LangChain ``BaseChatModel`` (Gemini, Ollama, OpenAI, …).
               The graph is model-agnostic — swap the model, the graph stays.
        checkpointer: Optional LangGraph checkpoint saver for multi-turn memory.
                      When provided, each thread_id maintains its own conversation
                      history. Use MemorySaver for in-process memory or a
                      persistent saver (SqliteSaver, PostgresSaver) for production.

    Returns:
        A compiled LangGraph ``CompiledGraph`` ready to ``.invoke()`` or
        ``.stream()``.
    """
    # Bind tools to the model so it knows what functions are available.
    # The model will return tool_calls in its response when it wants to use one.
    model_with_tools = model.bind_tools(TOOLS)

    # --- Node: agent --------------------------------------------------------
    # Prepends the system prompt on every call so it's always in context,
    # even after many tool turns that grow the message list.
    def agent_node(state: ResearchState) -> dict:
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
        response = model_with_tools.invoke(messages)
        return {"messages": [response]}

    # --- Node: tools --------------------------------------------------------
    # ToolNode handles the boilerplate: reads tool_calls from the last AI
    # message, dispatches each call to the matching function, and returns
    # ToolMessage results. No manual dispatch loop needed.
    tool_node = ToolNode(TOOLS)

    # --- Build graph --------------------------------------------------------
    graph = StateGraph(ResearchState)

    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)

    # Always start with the agent
    graph.add_edge(START, "agent")

    # After the agent runs, check if it wants to call a tool.
    # tools_condition returns "tools" if there are tool_calls, else END.
    graph.add_conditional_edges("agent", tools_condition)

    # After tools run, go back to the agent with the results
    graph.add_edge("tools", "agent")

    # Passing checkpointer here enables state persistence between .stream()
    # calls that share the same thread_id in their config dict.
    return graph.compile(checkpointer=checkpointer)
