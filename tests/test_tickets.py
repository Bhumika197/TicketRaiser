"""Unit tests for ticket status transition rules and ID parsing."""

import pytest

from app.tickets import (
    InvalidStatusTransitionError,
    parse_ticket_lookup_id,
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
