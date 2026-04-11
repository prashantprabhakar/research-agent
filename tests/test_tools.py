"""Tests for individual tool functions.

Tools are LangChain StructuredTool objects (decorated with @tool), so they
must be invoked via .invoke() rather than called directly.

    t.web_search.invoke("query")          # single-arg shorthand
    t.save_notes.invoke({"filename": ..., "content": ...})  # multi-arg
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from agent import tools as t


# ---------------------------------------------------------------------------
# web_search
# ---------------------------------------------------------------------------

def test_web_search_returns_list():
    """web_search should return a list of dicts."""
    results = t.web_search.invoke("Python programming language")
    assert isinstance(results, list)
    # May be empty if network unavailable, so just check type
    for r in results:
        assert "title" in r
        assert "url" in r
        assert "snippet" in r


def test_web_search_handles_error():
    """web_search should return an empty list on DDGS failure."""
    with patch("agent.tools.DDGS") as mock_ddgs:
        mock_ddgs.return_value.__enter__.return_value.text.side_effect = Exception("network error")
        results = t.web_search.invoke("anything")
    assert results == []


# ---------------------------------------------------------------------------
# fetch_page
# ---------------------------------------------------------------------------

SAMPLE_HTML = """
<html>
<head><title>Test</title></head>
<body>
  <nav>Navigation stuff</nav>
  <article>
    <h1>Main Article</h1>
    <p>This is the main content of the page with useful information.</p>
    <p>Second paragraph with more details about the topic.</p>
  </article>
  <footer>Footer stuff</footer>
</body>
</html>
"""


def test_fetch_page_extracts_article():
    """fetch_page should extract article text and skip nav/footer."""
    with patch("agent.tools.httpx.Client") as mock_client:
        mock_response = MagicMock()
        mock_response.text = SAMPLE_HTML
        mock_response.raise_for_status = MagicMock()
        mock_client.return_value.__enter__.return_value.get.return_value = mock_response

        result = t.fetch_page.invoke("https://example.com")

    assert "Main Article" in result
    assert "main content" in result
    # Nav and footer should be removed
    assert "Navigation stuff" not in result
    assert "Footer stuff" not in result


def test_fetch_page_truncates_long_content():
    """fetch_page should truncate content beyond MAX_PAGE_WORDS."""
    long_html = f"<html><body><article>{'word ' * 5000}</article></body></html>"

    with patch("agent.tools.httpx.Client") as mock_client:
        mock_response = MagicMock()
        mock_response.text = long_html
        mock_response.raise_for_status = MagicMock()
        mock_client.return_value.__enter__.return_value.get.return_value = mock_response

        result = t.fetch_page.invoke("https://example.com/long")

    word_count = len(result.split())
    assert word_count <= t.MAX_PAGE_WORDS + 10  # small buffer for truncation marker


def test_fetch_page_handles_timeout():
    """fetch_page should return an error string on timeout."""
    import httpx as _httpx

    with patch("agent.tools.httpx.Client") as mock_client:
        mock_client.return_value.__enter__.return_value.get.side_effect = _httpx.TimeoutException("timed out")

        result = t.fetch_page.invoke("https://slow.example.com")

    assert "Timeout" in result or "Error" in result


def test_fetch_page_handles_http_error():
    """fetch_page should return an error string on HTTP errors."""
    import httpx as _httpx

    with patch("agent.tools.httpx.Client") as mock_client:
        mock_response = MagicMock()
        mock_response.status_code = 404
        exc = _httpx.HTTPStatusError("not found", request=MagicMock(), response=mock_response)
        mock_client.return_value.__enter__.return_value.get.side_effect = exc

        result = t.fetch_page.invoke("https://example.com/missing")

    assert "404" in result or "HTTP" in result


# ---------------------------------------------------------------------------
# save_notes & list_saved_notes
# ---------------------------------------------------------------------------

def test_save_and_list_notes(tmp_path, monkeypatch):
    """save_notes should write a file; list_saved_notes should find it."""
    monkeypatch.setattr(t, "NOTES_DIR", tmp_path)

    content = "# Test Note\n\nSome content here."
    result = t.save_notes.invoke({"filename": "test-note.md", "content": content})

    assert "test-note.md" in result
    saved = (tmp_path / "test-note.md").read_text(encoding="utf-8")
    assert saved == content

    notes = t.list_saved_notes.invoke({})
    assert "test-note.md" in notes


def test_save_notes_adds_md_extension(tmp_path, monkeypatch):
    """save_notes should append .md if missing."""
    monkeypatch.setattr(t, "NOTES_DIR", tmp_path)

    t.save_notes.invoke({"filename": "no-extension", "content": "content"})
    assert (tmp_path / "no-extension.md").exists()


def test_list_saved_notes_empty(tmp_path, monkeypatch):
    """list_saved_notes should return a helpful message when empty."""
    monkeypatch.setattr(t, "NOTES_DIR", tmp_path)

    notes = t.list_saved_notes.invoke({})
    assert notes == ["No notes saved yet."]


def test_save_notes_sanitizes_filename(tmp_path, monkeypatch):
    """save_notes should sanitize unsafe characters in filenames."""
    monkeypatch.setattr(t, "NOTES_DIR", tmp_path)

    t.save_notes.invoke({"filename": "file:with*bad<chars>.md", "content": "content"})
    files = list(tmp_path.glob("*.md"))
    assert len(files) == 1
    # Unsafe chars should be replaced
    assert ":" not in files[0].name
    assert "*" not in files[0].name


# ---------------------------------------------------------------------------
# search_saved_notes
# ---------------------------------------------------------------------------

def test_search_saved_notes_finds_match(tmp_path, monkeypatch):
    """search_saved_notes should return excerpts from matching notes."""
    monkeypatch.setattr(t, "NOTES_DIR", tmp_path)

    (tmp_path / "rag.md").write_text("# RAG\nRetrieval Augmented Generation is a technique.", encoding="utf-8")

    result = t.search_saved_notes.invoke("retrieval augmented")
    assert "rag.md" in result
    assert "Retrieval" in result


def test_search_saved_notes_no_match(tmp_path, monkeypatch):
    """search_saved_notes should report no match clearly."""
    monkeypatch.setattr(t, "NOTES_DIR", tmp_path)

    (tmp_path / "rag.md").write_text("# RAG\nSome content.", encoding="utf-8")

    result = t.search_saved_notes.invoke("quantum computing")
    assert "No saved notes matched" in result


def test_search_saved_notes_empty_dir(tmp_path, monkeypatch):
    """search_saved_notes should report no notes gracefully."""
    monkeypatch.setattr(t, "NOTES_DIR", tmp_path)

    result = t.search_saved_notes.invoke("anything")
    assert "No saved notes found" in result
