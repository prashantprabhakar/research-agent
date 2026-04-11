"""Tool implementations for the research agent."""

import re
import time
from pathlib import Path

import httpx
from bs4 import BeautifulSoup
from ddgs import DDGS
from langchain_core.tools import tool

NOTES_DIR = Path(__file__).parent.parent / "notes"
MAX_PAGE_WORDS = 3000
MAX_RETRIES = 3
RETRY_DELAY = 2  # seconds


@tool
def web_search(query: str) -> list[dict]:
    """Search the web for a query and return top results.

    Args:
        query: The search query string.

    Returns:
        A list of dicts with keys: title, url, snippet.
    """
    results = []
    try:
        with DDGS() as ddgs:
            raw = list(ddgs.text(query, max_results=7))
        for r in raw:
            results.append({
                "title": r.get("title", ""),
                "url": r.get("href", ""),
                "snippet": r.get("body", ""),
            })
    except Exception as e:
        print(f"[web_search] Error: {e}")
    return results


@tool
def fetch_page(url: str) -> str:
    """Fetch and extract readable text content from a webpage.

    Args:
        url: The URL of the webpage to fetch.

    Returns:
        Cleaned text content of the page, truncated to ~3000 words.
    """
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        )
    }

    for attempt in range(MAX_RETRIES):
        try:
            with httpx.Client(timeout=15, follow_redirects=True) as client:
                response = client.get(url, headers=headers)
                response.raise_for_status()
                html = response.text
            break
        except httpx.TimeoutException:
            if attempt < MAX_RETRIES - 1:
                time.sleep(RETRY_DELAY)
                continue
            return f"[fetch_page] Timeout fetching {url}"
        except httpx.HTTPStatusError as e:
            return f"[fetch_page] HTTP {e.response.status_code} for {url}"
        except Exception as e:
            if attempt < MAX_RETRIES - 1:
                time.sleep(RETRY_DELAY)
                continue
            return f"[fetch_page] Error fetching {url}: {e}"

    soup = BeautifulSoup(html, "html.parser")

    # Remove noisy elements
    for tag in soup(["script", "style", "nav", "footer", "header",
                     "aside", "form", "noscript", "iframe", "ads",
                     "[class*='menu']", "[class*='sidebar']", "[class*='ad-']"]):
        tag.decompose()

    # Try to find the main content block
    main = (
        soup.find("article")
        or soup.find("main")
        or soup.find(id=re.compile(r"content|main|article", re.I))
        or soup.find(class_=re.compile(r"content|main|article|post|entry", re.I))
        or soup.body
    )

    if main is None:
        return "[fetch_page] Could not extract content from page."

    text = main.get_text(separator="\n")
    # Collapse whitespace
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    text = "\n".join(lines)

    # Truncate to MAX_PAGE_WORDS
    words = text.split()
    if len(words) > MAX_PAGE_WORDS:
        text = " ".join(words[:MAX_PAGE_WORDS]) + "\n\n[... content truncated ...]"

    return text or "[fetch_page] No readable content found."


@tool
def save_notes(filename: str, content: str) -> str:
    """Save research notes as a markdown file in the notes directory.

    Args:
        filename: The filename for the note (e.g. 'hallucinations-2026-04-06.md').
                  If no extension, .md is appended automatically.
        content: The markdown content to save.

    Returns:
        Confirmation message with the file path.
    """
    NOTES_DIR.mkdir(parents=True, exist_ok=True)

    # Sanitize filename
    filename = filename.strip()
    if not filename.endswith(".md"):
        filename += ".md"

    # Replace unsafe characters
    filename = re.sub(r'[<>:"/\\|?*]', "-", filename)

    filepath = NOTES_DIR / filename
    filepath.write_text(content, encoding="utf-8")
    return f"Notes saved to: {filepath}"


@tool
def list_saved_notes() -> list[str]:
    """List all previously saved research notes.

    Returns:
        A list of note filenames (without path) in the notes directory.
    """
    NOTES_DIR.mkdir(parents=True, exist_ok=True)
    notes = [f.name for f in sorted(NOTES_DIR.glob("*.md"))]
    return notes if notes else ["No notes saved yet."]


@tool
def search_saved_notes(query: str) -> str:
    """Search the content of previously saved research notes for a query.

    Use this BEFORE searching the web — if relevant research already exists
    locally, return it directly rather than re-fetching the same information.

    Performs case-insensitive keyword search across all note files and returns
    matching excerpts with the source filename.

    In a production system this would use vector embeddings (e.g. FAISS +
    sentence-transformers) for semantic similarity rather than keyword matching.

    Args:
        query: Keywords or phrase to search for in saved notes.

    Returns:
        Matching excerpts from notes, or a message if nothing is found.
    """
    NOTES_DIR.mkdir(parents=True, exist_ok=True)
    notes = sorted(NOTES_DIR.glob("*.md"))
    if not notes:
        return "No saved notes found."

    keywords = [w.lower() for w in query.split() if len(w) > 2]
    if not keywords:
        return "Query too short to search."

    results = []
    for note_path in notes:
        try:
            text = note_path.read_text(encoding="utf-8")
        except OSError:
            continue

        lines = text.splitlines()
        matched_lines = []
        for i, line in enumerate(lines):
            line_lower = line.lower()
            if any(kw in line_lower for kw in keywords):
                # Return a small window of context around the match
                start = max(0, i - 1)
                end = min(len(lines), i + 3)
                matched_lines.append("\n".join(lines[start:end]))

        if matched_lines:
            # Deduplicate and cap excerpts per file to avoid flooding context
            seen = set()
            unique = []
            for excerpt in matched_lines:
                if excerpt not in seen:
                    seen.add(excerpt)
                    unique.append(excerpt)
            excerpt_block = "\n---\n".join(unique[:5])
            results.append(f"### From: {note_path.name}\n{excerpt_block}")

    if not results:
        return f"No saved notes matched '{query}'."

    return "\n\n".join(results)


@tool
def export_to_pdf(filename: str) -> str:
    """Export a saved markdown note to a PDF file in the notes directory.

    Reads the .md file, renders it as a styled PDF using fpdf2, and saves
    the PDF alongside the source note.

    In a production system you might use weasyprint (full CSS support) or
    pandoc for richer typography — fpdf2 is chosen here for zero system
    dependencies (pure Python).

    Args:
        filename: The markdown filename to export (e.g. 'hallucinations-2026-04-06.md').
                  The .md extension is optional.

    Returns:
        Confirmation message with the PDF file path.
    """
    try:
        from fpdf import FPDF  # type: ignore
    except ImportError:
        return "[export_to_pdf] fpdf2 not installed. Run: pip install fpdf2"

    NOTES_DIR.mkdir(parents=True, exist_ok=True)

    # Normalise filename
    if not filename.endswith(".md"):
        filename += ".md"
    filename = re.sub(r'[<>:"/\\|?*]', "-", filename.strip())

    source = NOTES_DIR / filename
    if not source.exists():
        return f"[export_to_pdf] File not found: {source}"

    lines = source.read_text(encoding="utf-8").splitlines()

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_margins(20, 20, 20)

    for line in lines:
        stripped = line.strip()

        if stripped.startswith("# "):          # H1
            pdf.set_font("Helvetica", style="B", size=18)
            pdf.multi_cell(0, 10, stripped[2:])
            pdf.ln(2)
        elif stripped.startswith("## "):       # H2
            pdf.ln(3)
            pdf.set_font("Helvetica", style="B", size=14)
            pdf.multi_cell(0, 8, stripped[3:])
            pdf.ln(1)
        elif stripped.startswith("### "):      # H3
            pdf.ln(2)
            pdf.set_font("Helvetica", style="BI", size=12)
            pdf.multi_cell(0, 7, stripped[4:])
        elif stripped.startswith("- "):        # bullet
            pdf.set_font("Helvetica", size=11)
            pdf.multi_cell(0, 6, f"  \u2022  {stripped[2:]}")
        elif stripped.startswith("*") and stripped.endswith("*"):  # italic metadata
            pdf.set_font("Helvetica", style="I", size=10)
            pdf.multi_cell(0, 6, stripped.strip("*"))
        elif stripped == "":                   # blank line
            pdf.ln(3)
        else:                                  # body text
            pdf.set_font("Helvetica", size=11)
            pdf.multi_cell(0, 6, stripped)

    pdf_path = NOTES_DIR / filename.replace(".md", ".pdf")
    pdf.output(str(pdf_path))
    return f"PDF exported to: {pdf_path}"
