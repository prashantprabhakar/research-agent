"""Ollama provider — runs any locally-served Ollama model with tool calling.

Recommended models that support tool/function calling:
    llama3.1, llama3.2, llama3.3, mistral-nemo, qwen2.5, qwen2.5-coder,
    qwen3, phi4, deepseek-r1 (>=7b recommended for reliable tool use)

Quick start:
    ollama pull llama3.1        # download the model once
    ollama serve                # start the server (usually auto-started)

Required env vars:
    OLLAMA_MODEL  — model name to use, default ``llama3.1``
    OLLAMA_HOST   — base URL of the Ollama server, default ``http://localhost:11434``
"""

import json
import os

import ollama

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

# JSON-Schema tool definitions understood by Ollama / OpenAI-compatible APIs
_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "Search the web using DuckDuckGo and return the top results. "
                "Use this to find URLs and snippets about a topic."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query string.",
                    }
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_page",
            "description": (
                "Fetch a webpage and return its readable text content "
                "(truncated to ~3000 words). Use this to read a specific URL."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "The full URL of the webpage to fetch.",
                    }
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_notes",
            "description": (
                "Save research notes as a markdown file. "
                "Call this once you have gathered enough information."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {
                        "type": "string",
                        "description": (
                            "Filename for the note, e.g. 'topic-2026-04-06'. "
                            "The .md extension is added automatically."
                        ),
                    },
                    "content": {
                        "type": "string",
                        "description": "The full markdown content to save.",
                    },
                },
                "required": ["filename", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_saved_notes",
            "description": "List all previously saved research note filenames.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    },
]


class OllamaProvider(BaseProvider):
    """Ollama provider for local LLM inference with tool calling."""

    def __init__(self) -> None:
        self._model = os.environ.get("OLLAMA_MODEL", "llama3.1")
        host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        self._client = ollama.Client(host=host)

        # Verify the server is reachable
        try:
            self._client.list()
        except Exception as e:
            raise EnvironmentError(
                f"Cannot connect to Ollama at {host}. "
                "Make sure Ollama is running (`ollama serve`). "
                f"Original error: {e}"
            )

    def research(self, query: str, verbose: bool = True) -> str:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": query},
        ]

        for _ in range(MAX_ITERATIONS):
            response = self._client.chat(
                model=self._model,
                messages=messages,
                tools=_TOOLS,
            )

            assistant_msg = response.message
            # Append assistant turn so the model has full context
            messages.append(assistant_msg)

            tool_calls = assistant_msg.tool_calls
            if not tool_calls:
                return assistant_msg.content or ""

            # Execute each tool call and feed results back
            for tc in tool_calls:
                fn_name = tc.function.name
                fn_args = dict(tc.function.arguments) if tc.function.arguments else {}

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

                # Ollama expects tool results as plain strings
                messages.append({
                    "role": "tool",
                    "content": json.dumps(result) if not isinstance(result, str) else result,
                })

        return "Research stopped: reached maximum iteration limit."
