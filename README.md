# Research Agent

An autonomous research agent that takes a question, searches the web, reads relevant pages, synthesizes findings, and saves structured notes as markdown files.

## What It Does

```
You: "What are the latest techniques for reducing LLM hallucinations?"

Agent:
  1. Breaks the query into sub-questions
  2. Searches the web for each (via DuckDuckGo)
  3. Reads the most relevant pages
  4. Synthesizes a structured summary
  5. Saves to notes/hallucinations-2026-04-06.md
  6. Reports back with key findings + file path
```

Tool calls are printed live as the agent works so you can follow its reasoning.

## Setup

### 1. Get a Gemini API Key

Go to [aistudio.google.com](https://aistudio.google.com), click **Get API Key**. Free tier includes Gemini 2.0 Flash with generous rate limits.

### 2. Configure

```bash
cp .env.example .env
# Edit .env and set: GEMINI_API_KEY=your_key_here
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

## Usage

**Single query:**
```bash
python main.py "What are the latest LLM alignment techniques?"
```

**Quiet mode** (no tool-call progress output):
```bash
python main.py --quiet "Rust vs Go performance comparison 2025"
```

**Interactive mode** (with follow-up questions):
```bash
python main.py
```

Saved notes appear in `notes/` as markdown files.

## Project Structure

```
research-agent/
├── .env                    # Your GEMINI_API_KEY (not committed)
├── .env.example            # Template
├── requirements.txt
├── main.py                 # CLI entry point
├── agent/
│   ├── core.py             # ReAct loop — drives the tool-call cycle
│   ├── tools.py            # web_search, fetch_page, save_notes, list_saved_notes
│   └── prompts.py          # System prompt
├── notes/                  # Auto-created — saved research output
├── tests/
│   └── test_tools.py       # Unit tests for all 4 tools
└── dev-corner/             # Teaching notes on every concept in this project
```

## Tools Available to the Agent

| Tool | What It Does |
|---|---|
| `web_search(query)` | DuckDuckGo search, returns top 7 results with title, URL, snippet |
| `fetch_page(url)` | Fetches a URL, strips HTML noise, returns clean text (max 3000 words) |
| `save_notes(filename, content)` | Saves markdown to `notes/` directory |
| `list_saved_notes()` | Lists previously saved notes to avoid re-researching |

## Notes Output Format

Each saved note follows this structure:

```markdown
# [Topic Title]
*Researched: 2026-04-06*
*Sources: N pages read*

## Summary
...

## Key Findings
- ...

## Deep Dive: [Sub-topic]
...

## Open Questions
- ...

## Sources
- [Title](URL) — description
```

## Running Tests

```bash
pip install pytest
python -m pytest tests/ -v
```

## Tech Stack

| Layer | Library |
|---|---|
| LLM | Gemini 2.0 Flash via `google-genai` |
| Web Search | `ddgs` (DuckDuckGo) |
| Web Fetching | `httpx` |
| HTML Parsing | `beautifulsoup4` |
| Config | `python-dotenv` |

## Learn More

See [`dev-corner/`](dev-corner/README.md) for teaching notes covering the core concepts: tool use, the ReAct loop, context window management, prompt engineering, and agent reliability.
