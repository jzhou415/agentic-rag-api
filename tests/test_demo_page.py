"""Unit tests for the demo page (static file checks, no server needed)."""

from pathlib import Path

PAGE = Path(__file__).resolve().parent.parent / "ui" / "index.html"


def test_demo_page_exists_and_calls_predict():
    assert PAGE.is_file()
    html = PAGE.read_text(encoding="utf-8")
    assert "fetch('/predict'" in html
    assert 'X-API-Key' in html  # key field is sent when provided
    assert '<textarea id="q"' in html
    assert 'id="response"' in html  # answer + meta badges render here
    assert 'id="trace"' in html  # execution trace panel
