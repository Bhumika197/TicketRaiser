"""Unit tests for Incident Radar clustering, demo idempotency, cleanup, and Solve Before Submit."""

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import numpy as np

from app.radar import (
    DEMO_BATCH_TAG,
    cleanup_login_demo_tickets,
    cluster_tickets_by_similarity,
    seed_login_demo_tickets,
)
from app.search import find_solve_before_submit_suggestions


def _make_record(ticket_id: int, vec: np.ndarray, area: str = "login_auth", source: str = "app", mins_ago: int = 5):
    return {
        "ticket_id": ticket_id,
        "subject": f"Ticket {ticket_id}",
        "description": f"Issue text for ticket {ticket_id}",
        "product_area": area,
        "status": "Open",
        "priority": "High",
        "source": source,
        "created_at": datetime.now(timezone.utc) - timedelta(minutes=mins_ago),
        "embedding": vec,
    }


def test_radar_clusters_by_vector_similarity_not_product_area() -> None:
    # Base orthogonal directions
    login_a = np.zeros(384, dtype=np.float32)
    login_a[0] = 1.0
    login_b = np.zeros(384, dtype=np.float32)
    login_b[0] = 0.95
    login_b[1] = 0.31  # high cosine sim (~0.95) with login_a

    # Same product_area='login_auth', completely orthogonal vector (MUST NOT cluster!)
    unrelated = np.zeros(384, dtype=np.float32)
    unrelated[10] = 1.0

    records = [
        _make_record(1, login_a, area="login_auth", mins_ago=10),
        _make_record(2, login_b, area="login_auth", mins_ago=8),
        _make_record(3, login_a, area="api_integration", mins_ago=4),
        _make_record(4, unrelated, area="login_auth", mins_ago=2),
    ]
    clusters = cluster_tickets_by_similarity(records, min_tickets=3, similarity_threshold=0.75)
    assert len(clusters) == 1
    assert clusters[0]["ticket_count"] == 3
    assert {t["ticket_id"] for t in clusters[0]["tickets"]} == {1, 2, 3}
    assert clusters[0]["product_area"] == "login_auth"


def test_radar_returns_empty_below_min_tickets() -> None:
    v = np.zeros(384, dtype=np.float32)
    v[0] = 1.0
    records = [_make_record(1, v), _make_record(2, v)]
    assert cluster_tickets_by_similarity(records, min_tickets=3, similarity_threshold=0.70) == []


def test_seed_login_demo_tickets_is_idempotent() -> None:
    with patch("app.radar.get_existing_demo_ticket_ids", return_value=[10001, 10002, 10003, 10004, 10005]), patch(
        "app.radar.create_ticket"
    ) as mock_create:
        res = seed_login_demo_tickets(DEMO_BATCH_TAG)

    assert res["created"] is False
    assert len(res["ticket_ids"]) == 5
    mock_create.assert_not_called()


def test_cleanup_targets_only_demo_batch() -> None:
    cur = MagicMock()
    cur.fetchall.return_value = [{"ticket_id": 10001}, {"ticket_id": 10002}]
    cur.rowcount = 1
    conn = MagicMock()
    conn.cursor.return_value.__enter__.return_value = cur
    conn.cursor.return_value.__exit__.return_value = False

    @contextmanager
    def _ctx(*args, **kwargs):
        yield conn

    with patch("app.radar.get_conn", _ctx):
        res = cleanup_login_demo_tickets(DEMO_BATCH_TAG)

    assert res["deleted_count"] == 2
    first_sql = cur.execute.call_args_list[0].args[0]
    assert "source = 'demo'" in first_sql
    assert "demo_batch" in first_sql


def test_solve_before_submit_short_input_skips_search() -> None:
    called = False

    def fake_retrieve(*args, **kwargs):
        nonlocal called
        called = True
        return {}

    res = find_solve_before_submit_suggestions("hi", "", retrieve_fn=fake_retrieve)
    assert called is False
    assert res["tickets"] == []
    assert res["docs"] == []


def test_solve_before_submit_filters_by_threshold() -> None:
    def fake_retrieve(query, **kwargs):
        return {
            "query": query,
            "tickets": [
                {"ticket_id": 55, "similarity": 0.78, "description": "MFA error", "resolution_note": "Enable auto time sync."},
                {"ticket_id": 56, "similarity": 0.22, "description": "Invoice PDF", "resolution_note": "Re-download invoice."},
            ],
            "docs": [
                {"doc_name": "login_mfa_troubleshooting.md", "chunk_index": 1, "similarity": 0.72, "chunk_text": "Clock drift fix."},
            ],
            "max_similarity": 0.78,
        }

    res = find_solve_before_submit_suggestions(
        "MFA code invalid",
        "Authenticator says wrong code on phone",
        threshold=0.45,
        retrieve_fn=fake_retrieve,
    )
    assert len(res["tickets"]) == 1
    assert res["tickets"][0]["ticket_id"] == 55
    assert len(res["docs"]) == 1
