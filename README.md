# Research Agent

An autonomous research agent that takes a question, searches the web, reads relevant pages, synthesizes findings, and saves structured notes as markdown files.

## What It Does

```
You: "What are the latest techniques for reducing LLM hallucinations?"

Agent:
  1. Checks saved notes first (RAG — avoids redundant web searches)
  2. Breaks the query into sub-questions
  3. Searches the web for each (via DuckDuckGo)
  4. Reads the most relevant pages
  5. Synthesizes a structured summary
  6. Saves to notes/hallucinations-2026-04-06.md
  7. Reports back with key findings + file path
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

**Interactive mode** (multi-turn — agent remembers prior queries in the session):
```bash
python main.py
```

**Scheduled digest** (research all topics in `topics.yaml`):
```bash
python digest.py
```

Saved notes appear in `notes/` as markdown files.

## Project Structure

```
research-agent/
├── .env                    # Your GEMINI_API_KEY (not committed)
├── .env.example            # Template
├── requirements.txt
├── main.py                 # CLI entry point
├── digest.py               # Scheduled digest runner
├── topics.yaml             # Topics for the digest
├── agent/
│   ├── core.py             # ReAct loop with multi-turn memory (MemorySaver)
│   ├── graph.py            # LangGraph graph definition
│   ├── tools.py            # All agent tools (search, fetch, notes, RAG, PDF)
│   ├── prompts.py          # System prompt
│   └── providers/
│       └── models.py       # LLM factory (Gemini / Ollama)
├── notes/                  # Auto-created — saved research output
├── tests/
│   └── test_tools.py       # Unit tests for tools
└── dev-corner/             # Teaching notes on every concept in this project
```

## Tools Available to the Agent

| Tool | What It Does |
|---|---|
| `search_saved_notes(query)` | Keyword search over saved notes — checked first to avoid redundant web fetches |
| `web_search(query)` | DuckDuckGo search, returns top 7 results with title, URL, snippet |
| `fetch_page(url)` | Fetches a URL, strips HTML noise, returns clean text (max 3000 words) |
| `save_notes(filename, content)` | Saves markdown to `notes/` directory |
| `list_saved_notes()` | Lists previously saved notes |
| `export_to_pdf(filename)` | Exports a saved `.md` note to PDF using `fpdf2` |

## Phase 3 Features

### Multi-turn Memory
Interactive mode keeps all queries in a single conversation thread — the agent remembers what it found earlier and avoids re-fetching the same pages.

```
Query> What is RAG?
[agent researches RAG, saves notes]

Query> Go deeper on vector databases
[agent knows the RAG context, extends the research]
```

Backed by LangGraph's `MemorySaver`. In production, swap it for `SqliteSaver` or `PostgresSaver` so memory persists across restarts.

### RAG over Saved Notes
Before hitting the web, the agent calls `search_saved_notes` to check if the topic was already researched. Matching excerpts are returned so the agent can supplement rather than re-fetch.

> In production this would use vector embeddings (e.g. FAISS + sentence-transformers) for semantic similarity instead of keyword matching.

### Scheduled Digest
Edit `topics.yaml` with your recurring research interests, then schedule `digest.py`:

```yaml
# topics.yaml
topics:
  - "Latest AI research papers this week"
  - "Python ecosystem news 2026"
```

```bash
# Run manually
python digest.py

# Windows Task Scheduler: run daily at 07:00
# Linux/macOS cron: 0 7 * * * cd /path/to/research-agent && python digest.py
```

### Export to PDF
Ask the agent to export any saved note:
```
"Export my hallucinations note to PDF"
```
Or call directly:
```bash
python -c "from agent.tools import export_to_pdf; print(export_to_pdf.invoke({'filename': 'my-note.md'}))"
```

## Notes Output Format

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
python -m pytest tests/ -v
```

## Tech Stack

| Layer | Library |
|---|---|
| LLM | Gemini 2.0 Flash via `langchain-google-genai` |
| Agent framework | LangGraph (ReAct loop + checkpointing) |
| Web Search | `ddgs` (DuckDuckGo) |
| Web Fetching | `httpx` |
| HTML Parsing | `beautifulsoup4` |
| PDF Export | `fpdf2` |
| Config | `python-dotenv` |

## Learn More

See [`dev-corner/`](dev-corner/README.md) for teaching notes covering the core concepts: tool use, the ReAct loop, context window management, prompt engineering, and agent reliability.
