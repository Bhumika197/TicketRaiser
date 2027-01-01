"""Unit tests for the local CSV loader (scripts/load_and_embed.py)."""

from __future__ import annotations

import csv
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from scripts import load_and_embed as loader


def _write_sample_csv(path: Path) -> None:
    rows = [
        {
            "ticket_id": "TCKT_000101",
            "created_at": "2025-05-01T10:00:00",
            "product_area": "login_auth",
            "issue_type": "account_access",
            "priority": "urgent",
            "status": "resolved",
            "initial_message": "Cannot sign in with MFA code. Clock seems out of sync.",
            "resolution_summary": "Resynced authenticator app time and verified successful login.",
            "region": "EU",
        },
        {
            "ticket_id": "TCKT_000102",
            "created_at": "2025-05-02T11:30:00Z",
            "product_area": "billing",
            "issue_type": "billing_problem",
            "priority": "low",
            "status": "closed_no_action",
            "initial_message": "Invoice question about renewal charge.",
            "resolution_summary": "Ticket closed without further action after no response from the customer.",
            "region": "",
        },
    ]
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def test_normalizers_and_parsers() -> None:
    assert loader.normalize_status("closed_no_action") == "Closed"
    assert loader.normalize_status("on_hold") == "In Progress"
    assert loader.normalize_status("resolved") == "Resolved"
    assert loader.normalize_status("unknown") == "Open"

    assert loader.normalize_priority("critical") == "Urgent"
    assert loader.normalize_priority("med") == "Medium"
    assert loader.normalize_priority("") == "Medium"

    assert loader.parse_numeric_id("TCKT_000421", 1) == 421
    assert loader.parse_numeric_id(None, 7) == 7
    assert loader.derive_subject("First sentence. Second sentence.") == "First sentence."
    assert loader.parse_timestamp("2025-05-02T11:30:00Z") is not None
    assert loader.parse_timestamp("not-a-date") is None


def test_validate_column_map_checks_required_and_real_columns() -> None:
    cols = ["ticket_id", "initial_message", "product_area"]
    loader.validate_column_map({"description": "initial_message", "product_area": "product_area"}, cols)

    with pytest.raises(ValueError):
        loader.validate_column_map({"description": None, "product_area": "product_area"}, cols)

    with pytest.raises(KeyError):
        loader.validate_column_map({"description": "missing_col", "product_area": "product_area"}, cols)


def test_inspect_csv_and_prepare_ticket_row(tmp_path: Path) -> None:
    csv_path = tmp_path / "tickets.csv"
    _write_sample_csv(csv_path)

    report = loader.inspect_csv_file(csv_path)
    assert report["total_rows"] == 2
    assert "resolution_summary" in report["repetition"]
    assert report["repetition"]["resolution_summary"]["unique_values"] == 2

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))

    t1, c1 = loader.prepare_ticket_row(rows[0], 1, loader.DEFAULT_COLUMN_MAP, extra_cols=["region"])
    assert t1[0] == 101
    assert t1[6] == "Urgent"
    assert t1[7] == "Resolved"
    assert c1[0][3]["has_verified_solution"] is True

    # Non-actionable "no response" close must NOT be flagged as verified solution
    t2, c2 = loader.prepare_ticket_row(rows[1], 2, loader.DEFAULT_COLUMN_MAP, extra_cols=["region"])
    assert t2[0] == 102
    assert t2[7] == "Closed"
    assert c2[0][3]["has_verified_solution"] is False


def test_load_csv_to_neon_batches_and_syncs_sequence(tmp_path: Path) -> None:
    csv_path = tmp_path / "tickets.csv"
    _write_sample_csv(csv_path)

    calls: list[tuple[str, object]] = []
    commits = 0

    class FakeCursor:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def executemany(self, sql, params):
            calls.append((sql, list(params)))

        def execute(self, sql, params=None):
            calls.append((sql, params))

        def fetchone(self):
            return {"setval": 102}

    class FakeConn:
        def cursor(self):
            return FakeCursor()

        def commit(self):
            nonlocal commits
            commits += 1

    @contextmanager
    def fake_get_conn():
        yield FakeConn()

    fake_vecs = [np.ones(384, dtype=np.float32)]

    with (
        patch.object(loader, "get_conn", fake_get_conn),
        patch.object(loader, "embed_texts", side_effect=lambda texts: fake_vecs * len(texts)),
    ):
        result = loader.load_csv_to_neon(
            csv_path=csv_path,
            column_map=loader.DEFAULT_COLUMN_MAP,
            limit=10,
            batch_size=1,
        )

    assert result["rows_processed"] == 2
    assert result["vectors_upserted"] == 2
    assert result["next_app_ticket_id"] == 103
    assert commits >= 3  # 2 batch commits + 1 seq sync commit
    assert any("ON CONFLICT (ticket_id) DO NOTHING" in sql for sql, _ in calls)
    assert any("setval('ticket_id_seq'" in sql for sql, _ in calls)
