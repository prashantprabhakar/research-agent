"""Gemini provider — uses the google-genai SDK with native function calling."""

import os

import google.genai as genai
from google.genai import types

from ..prompts import SYSTEM_PROMPT
from ..tools import fetch_page, list_saved_notes, save_notes, web_search
from .base import BaseProvider

MAX_ITERATIONS = 15

_TOOL_MAP = {
    "web_search": web_search,
    "fetch_page": fetch_page,
    "save_notes": save_notes,
    "list_saved_notes": list_saved_notes,
}


class GeminiProvider(BaseProvider):
    """Google Gemini provider via the google-genai SDK.

    Required env vars:
        GEMINI_API_KEY  — API key from aistudio.google.com
        GEMINI_MODEL    — (optional) model name, default ``gemini-1.5-flash``
    """

    def __init__(self) -> None:
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "GEMINI_API_KEY not found. "
                "Set it in your .env file or as an environment variable."
            )

        model = os.environ.get("GEMINI_MODEL", "gemini-1.5-flash")
        self._model = model

        self._client = genai.Client(api_key=api_key)
        self._config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            tools=[web_search, fetch_page, save_notes, list_saved_notes],
            automatic_function_calling=types.AutomaticFunctionCallingConfig(
                disable=True  # We drive the loop manually for visibility
            ),
        )

    def research(self, query: str, verbose: bool = True) -> str:
        chat = self._client.chats.create(model=self._model, config=self._config)

        message = query
        iterations = 0

        while iterations < MAX_ITERATIONS:
            iterations += 1
            response = chat.send_message(message)

            function_calls = response.function_calls
            text = response.text

            if not function_calls:
                return text or ""

            response_parts = []
            for fc in function_calls:
                fn_name = fc.name
                fn_args = dict(fc.args) if fc.args else {}

                if verbose:
                    self._print_tool_call(fn_name, fn_args)

                fn = _TOOL_MAP.get(fn_name)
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

            message = response_parts

        return "Research stopped: reached maximum iteration limit."
