"""Core research agent — ReAct loop powered by Gemini function calling."""

import os

import google.genai as genai
from google.genai import types
from dotenv import load_dotenv

from .prompts import SYSTEM_PROMPT
from .tools import fetch_page, list_saved_notes, save_notes, web_search

load_dotenv()

MAX_ITERATIONS = 15  # Safety cap on tool-call rounds

TOOL_MAP = {
    "web_search": web_search,
    "fetch_page": fetch_page,
    "save_notes": save_notes,
    "list_saved_notes": list_saved_notes,
}


class ResearchAgent:
    def __init__(self):
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "GEMINI_API_KEY not found. "
                "Set it in your .env file or as an environment variable."
            )

        self.client = genai.Client(api_key=api_key)
        self.config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            tools=[web_search, fetch_page, save_notes, list_saved_notes],
            automatic_function_calling=types.AutomaticFunctionCallingConfig(
                disable=True  # We drive the loop manually for visibility
            ),
        )

    def research(self, query: str, verbose: bool = True) -> str:
        """Run the research agent on a user query using a manual ReAct loop.

        Args:
            query: The research question or topic.
            verbose: Whether to print tool-call progress to stdout.

        Returns:
            The agent's final text response.
        """
        chat = self.client.chats.create(
            model="gemini-1.5-flash",
            config=self.config,
        )

        message = query
        iterations = 0

        while iterations < MAX_ITERATIONS:
            iterations += 1
            response = chat.send_message(message)

            # Collect function calls from all candidates/parts
            function_calls = response.function_calls  # convenience property
            text = response.text  # may be None if tool calls present

            if not function_calls:
                return text or ""

            # Execute all tool calls and build function response parts
            response_parts = []
            for fc in function_calls:
                fn_name = fc.name
                fn_args = dict(fc.args) if fc.args else {}

                if verbose:
                    self._print_tool_call(fn_name, fn_args)

                fn = TOOL_MAP.get(fn_name)
                if fn is None:
                    result = f"Unknown tool: {fn_name}"
                else:
                    try:
                        result = fn(**fn_args)
                    except Exception as e:
                        result = f"Tool error: {e}"

                if verbose:
                    self._print_tool_result(fn_name, result)

                response_parts.append(
                    types.Part.from_function_response(
                        name=fn_name,
                        response={"result": result},
                    )
                )

            # Send all tool results back in one message
            message = response_parts

        return "Research stopped: reached maximum iteration limit."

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
