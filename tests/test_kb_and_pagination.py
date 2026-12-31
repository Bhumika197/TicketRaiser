"""Unit tests for KB document normalization/validation and paginated directory helpers."""

from contextlib import contextmanager
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from app.kb import _normalize_doc_name, upsert_kb_document
from app.tickets import count_table_tickets, record_ai_reply_history, search_table_tickets


def test_normalize_doc_name() -> None:
    assert _normalize_doc_name("VPN Setup Guide") == "vpn_setup_guide.md"
    assert _normalize_doc_name("sso_fix.md") == "sso_fix.md"
    assert _normalize_doc_name("Bad/Name!!").endswith(".md")
    with pytest.raises(ValueError):
        _normalize_doc_name("   ")


def test_upsert_kb_document_validation_and_chunking() -> None:
    with pytest.raises(ValueError, match="title"):
        upsert_kb_document(doc_name="a.md", title="", product_area="login_auth", content="x" * 60)
    with pytest.raises(ValueError, match="40 characters"):
        upsert_kb_document(doc_name="a.md", title="Title", product_area="login_auth", content="short")

    cur = MagicMock()
    cur.fetchone.return_value = {"doc_id": 7}
    conn = MagicMock()
    conn.cursor.return_value.__enter__.return_value = cur
    conn.cursor.return_value.__exit__.return_value = False

    @contextmanager
    def _ctx(*args, **kwargs):
        yield conn

    fake_vec = np.ones(384, dtype=np.float32)
    with patch("app.kb.get_conn", _ctx), patch("app.kb.embed_texts", return_value=[fake_vec]):
        res = upsert_kb_document(
            doc_name="vpn_guide",
            title="VPN Setup Guide",
            product_area="api_integration",
            content="Install the corporate VPN client, import your profile, and confirm MFA handshake succeeds.",
        )

    assert res["doc_name"] == "vpn_guide.md"
    assert res["chunks"] == 1
    assert cur.execute.call_count == 3  # upsert doc, delete stale chunks, upsert chunk 0


def test_pagination_sql_passes_limit_and_offset() -> None:
    with patch("app.tickets.fetch_one", return_value={"cnt": 10000}) as mock_one:
        assert count_table_tickets(query="T-10001") == 10000
        sql, params = mock_one.call_args.args
        assert "COUNT(*)" in sql
        assert params[0] == 10001

    with patch("app.tickets.fetch_all", return_value=[]) as mock_all:
        search_table_tickets(query="login", status_filter="Open", limit=25, offset=50)
        sql, params = mock_all.call_args.args
        assert "LIMIT %s OFFSET %s" in sql
        assert params[-2:] == [25, 50]


def test_record_ai_reply_history() -> None:
    with pytest.raises(ValueError, match="empty"):
        record_ai_reply_history(1, reply_text="   ", provider="gemini", model="m")

    cur = MagicMock()
    conn = MagicMock()
    conn.cursor.return_value.__enter__.return_value = cur
    conn.cursor.return_value.__exit__.return_value = False

    @contextmanager
    def _ctx(*args, **kwargs):
        yield conn

    with patch("app.tickets.get_conn", _ctx):
        record_ai_reply_history(42, reply_text="Reset MFA per login_mfa_troubleshooting.md", provider="gemini", model="gemini-3.1-flash-lite")

    sql, params = cur.execute.call_args.args
    assert "'ai_reply'" in sql
    assert "'ai_assistant'" in sql
    assert params[0] == 42
    assert params[1] == "gemini/gemini-3.1-flash-lite"
