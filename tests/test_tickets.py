"""Unit tests for ticket transitions, ID parsing, self-learning, create & update flows."""

from contextlib import contextmanager
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from app.tickets import (
    InvalidStatusTransitionError,
    create_ticket,
    is_meaningful_resolution,
    parse_ticket_lookup_id,
    update_ticket,
    validate_status_transition,
)


@pytest.mark.parametrize(
    ("current", "target"),
    [
        ("Open", "Open"),
        ("Open", "In Progress"),
        ("In Progress", "In Progress"),
        ("In Progress", "Resolved"),
        ("Resolved", "Resolved"),
        ("Resolved", "Closed"),
        ("Closed", "Closed"),
    ],
)
def test_valid_transitions(current: str, target: str) -> None:
    validate_status_transition(current, target)


@pytest.mark.parametrize(
    ("current", "target"),
    [
        ("Open", "Resolved"),
        ("Open", "Closed"),
        ("In Progress", "Open"),
        ("In Progress", "Closed"),
        ("Resolved", "Open"),
        ("Resolved", "In Progress"),
        ("Closed", "Open"),
        ("Closed", "In Progress"),
        ("Closed", "Resolved"),
        ("Open", "InvalidStatus"),
    ],
)
def test_invalid_transitions_blocked(current: str, target: str) -> None:
    with pytest.raises(InvalidStatusTransitionError):
        validate_status_transition(current, target)


def test_parse_ticket_lookup_id() -> None:
    assert parse_ticket_lookup_id(1) == 1
    assert parse_ticket_lookup_id("10001") == 10001
    assert parse_ticket_lookup_id("TCKT_000042") == 42
    assert parse_ticket_lookup_id("tckt-000999") == 999
    with pytest.raises(ValueError):
        parse_ticket_lookup_id("")
    with pytest.raises(ValueError):
        parse_ticket_lookup_id("0")
    with pytest.raises(ValueError):
        parse_ticket_lookup_id("ABC_123")


@pytest.mark.parametrize(
    "bad_note",
    [
        None,
        "",
        "   ",
        "ok",
        "done",
        "fixed",
        "n/a",
        "Ticket closed without further action after no response from the customer.",
        "too short",
    ],
)
def test_meaningless_resolution_rejected(bad_note) -> None:
    assert is_meaningful_resolution(bad_note) is False


def test_meaningful_resolution_accepted() -> None:
    assert (
        is_meaningful_resolution(
            "Enabled automatic network time sync on mobile device and reset TOTP MFA token."
        )
        is True
    )


def _mock_conn(cur):
    conn = MagicMock()
    conn.cursor.return_value.__enter__.return_value = cur
    conn.cursor.return_value.__exit__.return_value = False

    @contextmanager
    def _ctx(*args, **kwargs):
        yield conn

    return _ctx


def test_create_ticket_validation_and_vector_upsert() -> None:
    with pytest.raises(ValueError, match="Subject"):
        create_ticket(subject="", description="desc", product_area="login_auth")
    with pytest.raises(ValueError, match="Description"):
        create_ticket(subject="subj", description="  ", product_area="login_auth")
    with pytest.raises(ValueError, match="Priority"):
        create_ticket(subject="subj", description="desc", product_area="login_auth", priority="Severe")

    cur = MagicMock()
    cur.fetchone.return_value = {
        "ticket_id": 10001,
        "subject": "SSO error",
        "description": "Users see 502 on SSO callback",
        "product_area": "login_auth",
        "priority": "High",
        "status": "Open",
        "assignee": "Unassigned",
        "source": "app",
    }
    fake_vec = np.ones(384, dtype=np.float32)

    with patch("app.tickets.get_conn", _mock_conn(cur)), patch(
        "app.tickets.embed_texts", return_value=[fake_vec]
    ):
        created = create_ticket(
            subject="SSO error",
            description="Users see 502 on SSO callback",
            product_area="login_auth",
            priority="High",
        )

    assert created["ticket_id"] == 10001
    assert created["status"] == "Open"
    assert created["embedding_chunks"] == 1
    assert created["has_verified_solution"] is False
    # Ensures ticket INSERT, history INSERT, delete stale chunks, and embedding UPSERT ran
    assert cur.execute.call_count == 4


def test_update_to_resolved_requires_meaningful_note_and_refreshes_vector() -> None:
    existing_row = {
        "ticket_id": 10001,
        "subject": "MFA invalid code",
        "description": "6-digit code rejected",
        "product_area": "login_auth",
        "priority": "High",
        "status": "In Progress",
        "assignee": "Alice",
        "resolution_note": None,
    }
    cur_bad = MagicMock()
    cur_bad.fetchone.return_value = existing_row

    with patch("app.tickets.get_conn", _mock_conn(cur_bad)):
        with pytest.raises(ValueError, match="meaningful resolution note"):
            update_ticket(10001, new_status="Resolved", resolution_note="fixed")

    updated_row = dict(
        existing_row,
        status="Resolved",
        resolution_note="Reset MFA device and instructed user to enable automatic clock sync.",
    )
    cur_ok = MagicMock()
    cur_ok.fetchone.side_effect = [existing_row, updated_row]
    fake_vec = np.ones(384, dtype=np.float32)

    with patch("app.tickets.get_conn", _mock_conn(cur_ok)), patch(
        "app.tickets.embed_texts", return_value=[fake_vec]
    ):
        res = update_ticket(
            10001,
            new_status="Resolved",
            resolution_note="Reset MFA device and instructed user to enable automatic clock sync.",
            changed_by="alice",
        )

    assert res["status"] == "Resolved"
    assert res["has_verified_solution"] is True
    assert res["embedding_chunks"] == 1
    assert res["changes_logged"] == 2  # status + resolution_note
