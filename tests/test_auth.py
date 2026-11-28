"""Unit tests for API-key auth (no I/O, no server)."""

from agentic_rag.auth import extract_api_key, verify_api_key

KEYS = {"sk-test-123", "sk-test-456"}


def test_verify_valid_key():
    assert verify_api_key("sk-test-123", KEYS)


def test_verify_wrong_key():
    assert not verify_api_key("sk-nope", KEYS)


def test_verify_empty_key():
    assert not verify_api_key("", KEYS)


def test_verify_fails_closed_without_configured_keys():
    assert not verify_api_key("sk-test-123", set())


def test_extract_header_case_insensitive():
    assert extract_api_key({"X-API-KEY": "sk-test-123"}) == "sk-test-123"
    assert extract_api_key({"x-api-key": "  sk-test-123  "}) == "sk-test-123"


def test_extract_missing_header():
    assert extract_api_key({"Authorization": "Bearer x"}) == ""
