"""Unit tests for RAG similarity threshold, citation prompt, and LLM fallback."""

from app.config import Settings
from app.rag import (
    LLMCallError,
    NOT_FOUND_MESSAGE,
    build_rag_prompt,
    draft_rag_reply,
    generate_with_fallback,
)


def _dummy_settings(**overrides) -> Settings:
    base = dict(
        database_url="postgresql://u:p@h/db?sslmode=require",
        llm_provider="gemini",
        llm_fallback_provider="groq",
        gemini_api_key="",
        gemini_model="gemini-3.1-flash-lite",
        groq_api_key="",
        groq_model="llama-3.1-8b-instant",
        embedding_model="sentence-transformers/all-MiniLM-L6-v2",
        embedding_dim=384,
        embedding_max_tokens=256,
        rag_similarity_threshold=0.45,
        rag_top_k_tickets=5,
        rag_top_k_docs=3,
        radar_window_minutes=60,
        radar_min_tickets=3,
        radar_similarity_threshold=0.72,
        default_assignee="Unassigned",
    )
    base.update(overrides)
    return Settings(**base)


def test_below_threshold_returns_not_found_without_calling_llm() -> None:
    called = False

    def fake_retrieve(query, **kwargs):
        return {
            "query": query,
            "tickets": [{"ticket_id": 10, "similarity": 0.25, "product_area": "billing", "description": "x", "resolution_note": "y"}],
            "docs": [{"doc_name": "billing_and_invoices.md", "chunk_index": 0, "similarity": 0.30, "chunk_text": "z"}],
            "max_similarity": 0.30,
        }

    def fake_llm(prompt, cfg):
        nonlocal called
        called = True
        return ("should not run", "gemini", "m", [])

    result = draft_rag_reply(
        "random unrelated question",
        threshold=0.45,
        retrieve_fn=fake_retrieve,
        llm_fn=fake_llm,
        cfg=_dummy_settings(),
    )
    assert result.status == "not_found"
    assert result.reply == NOT_FOUND_MESSAGE
    assert result.cited_tickets == []
    assert result.cited_docs == []
    assert called is False


def test_above_threshold_calls_llm_with_citations() -> None:
    captured_prompt = ""

    def fake_retrieve(query, **kwargs):
        return {
            "query": query,
            "tickets": [{"ticket_id": 42, "similarity": 0.78, "product_area": "login_auth", "description": "MFA fails", "resolution_note": "Reset MFA"}],
            "docs": [{"doc_name": "login_mfa_troubleshooting.md", "chunk_index": 1, "similarity": 0.81, "chunk_text": "Enable automatic date/time."}],
            "max_similarity": 0.81,
        }

    def fake_llm(prompt, cfg):
        nonlocal captured_prompt
        captured_prompt = prompt
        return ("Try auto time sync (login_mfa_troubleshooting.md, Ticket #42).", "groq", "llama-3.1-8b-instant", ["gemini failed"])

    result = draft_rag_reply(
        "MFA code invalid",
        threshold=0.45,
        retrieve_fn=fake_retrieve,
        llm_fn=fake_llm,
        cfg=_dummy_settings(),
    )
    assert result.status == "ok"
    assert result.provider_used == "groq"
    assert "Ticket #42" in captured_prompt
    assert "login_mfa_troubleshooting.md" in captured_prompt
    assert len(result.cited_tickets) == 1
    assert len(result.cited_docs) == 1


def test_llm_error_handled_gracefully() -> None:
    def fake_retrieve(query, **kwargs):
        return {
            "query": query,
            "tickets": [],
            "docs": [{"doc_name": "api_and_data_export.md", "chunk_index": 0, "similarity": 0.70, "chunk_text": "Wait Retry-After header."}],
            "max_similarity": 0.70,
        }

    def failing_llm(prompt, cfg):
        raise LLMCallError("429 rate limit exceeded")

    result = draft_rag_reply(
        "HTTP 429 error",
        threshold=0.45,
        retrieve_fn=fake_retrieve,
        llm_fn=failing_llm,
        cfg=_dummy_settings(),
    )
    assert result.status == "llm_error"
    assert "429" in result.reply
    assert len(result.cited_docs) == 1


def test_generate_with_fallback_when_no_keys_set() -> None:
    try:
        generate_with_fallback("test prompt", cfg=_dummy_settings())
        raise AssertionError("Expected LLMCallError when no keys are configured")
    except LLMCallError as exc:
        msg = str(exc)
        assert "gemini" in msg.lower()
        assert "groq" in msg.lower()


def test_build_rag_prompt_contains_strict_rules() -> None:
    prompt = build_rag_prompt("test", [], [])
    assert "not found" in prompt.lower()
    assert "Do NOT invent" in prompt
