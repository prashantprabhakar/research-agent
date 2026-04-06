"""Tool implementations for the research agent."""

import os
import re
import time
from datetime import date
from pathlib import Path
from typing import Optional

import httpx
from bs4 import BeautifulSoup
from ddgs import DDGS

NOTES_DIR = Path(__file__).parent.parent / "notes"
MAX_PAGE_WORDS = 3000
MAX_RETRIES = 3
RETRY_DELAY = 2  # seconds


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


def list_saved_notes() -> list[str]:
    """List all previously saved research notes.

    Returns:
        A list of note filenames (without path) in the notes directory.
    """
    NOTES_DIR.mkdir(parents=True, exist_ok=True)
    notes = [f.name for f in sorted(NOTES_DIR.glob("*.md"))]
    return notes if notes else ["No notes saved yet."]
