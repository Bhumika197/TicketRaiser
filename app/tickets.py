"""Ticket CRUD, sequence-backed IDs, strict status workflow, history, and vector sync.

All SQL uses psycopg parameterized placeholders (%s).
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any

from psycopg.types.json import Jsonb

from app.config import load_settings
from app.db import fetch_all, fetch_one, get_conn
from app.embeddings import (
    build_ticket_embedding_text,
    chunk_ticket_text,
    embed_texts,
)

# Strict linear lifecycle: Open -> In Progress -> Resolved -> Closed
STATUS_ORDER = ("Open", "In Progress", "Resolved", "Closed")

NEXT_ALLOWED_STATUS: dict[str, str | None] = {
    "Open": "In Progress",
    "In Progress": "Resolved",
    "Resolved": "Closed",
    "Closed": None,
}

PRODUCT_AREAS = (
    "login_auth",
    "billing",
    "api_integration",
    "data_export",
    "mobile_app",
    "analytics_dashboard",
    "notifications",
    "other",
)

PRIORITIES = ("Low", "Medium", "High", "Urgent")


class InvalidStatusTransitionError(ValueError):
    """Raised when attempting a disallowed ticket status jump."""


class TicketNotFoundError(LookupError):
    """Raised when no ticket exists for the requested ID."""


def validate_status_transition(current_status: str, new_status: str) -> None:
    """Allow staying on the same status or moving exactly one step forward.

    Valid flow: Open -> In Progress -> Resolved -> Closed.
    Blocks skips (e.g. Open -> Resolved) and rollbacks (e.g. Resolved -> Open).
    """
    if new_status not in STATUS_ORDER:
        raise InvalidStatusTransitionError(
            f"Unknown status '{new_status}'. Allowed values: {', '.join(STATUS_ORDER)}."
        )
    if current_status not in STATUS_ORDER:
        raise InvalidStatusTransitionError(
            f"Current status '{current_status}' is invalid."
        )
    if new_status == current_status:
        return

    allowed_next = NEXT_ALLOWED_STATUS[current_status]
    if new_status != allowed_next:
        if allowed_next is None:
            raise InvalidStatusTransitionError(
                f"Invalid jump: '{current_status}' is terminal and cannot move to '{new_status}'."
            )
        raise InvalidStatusTransitionError(
            f"Invalid jump: '{current_status}' -> '{new_status}' is blocked. "
            f"Next allowed status is '{allowed_next}'."
        )


def parse_ticket_lookup_id(raw_value: str | int) -> int:
    """Parse either numeric IDs ('10001') or dataset strings ('TCKT_000001')."""
    if isinstance(raw_value, int):
        if raw_value <= 0:
            raise ValueError("Ticket ID must be a positive number.")
        return raw_value

    text = str(raw_value or "").strip()
    if not text:
        raise ValueError("Please enter a ticket ID.")
    if text.isdigit():
        val = int(text)
        if val <= 0:
            raise ValueError("Ticket ID must be a positive number.")
        return val

    match = re.fullmatch(r"TCKT[_-]?(\d+)", text, flags=re.IGNORECASE)
    if match:
        val = int(match.group(1))
        if val > 0:
            return val

    raise ValueError(f"Invalid ticket ID format: '{text}'. Use e.g. 10001 or TCKT_000001.")


def _upsert_ticket_embeddings(
    cur,
    *,
    ticket_id: int,
    subject: str,
    description: str,
    product_area: str,
    priority: str,
    status: str,
    resolution_note: str | None,
) -> int:
    """Embed ticket text (1 vector unless >180 words) and upsert into ticket_embeddings."""
    embedded_text = build_ticket_embedding_text(
        subject=subject,
        description=description,
        product_area=product_area,
        priority=priority,
        status=status,
        resolution_note=resolution_note,
    )
    chunks = chunk_ticket_text(embedded_text)
    vectors = embed_texts(chunks)

    # Delete stale chunks if an update shortened the text
    cur.execute(
        "DELETE FROM ticket_embeddings WHERE ticket_id = %s AND chunk_index >= %s",
        (ticket_id, len(chunks)),
    )

    for idx, (chunk_str, vec) in enumerate(zip(chunks, vectors)):
        emb_meta = {
            "status": status,
            "product_area": product_area,
            "priority": priority,
            "has_resolution": bool(resolution_note and resolution_note.strip()),
            "total_chunks": len(chunks),
            "word_count": len(chunk_str.split()),
        }
        cur.execute(
            """
            INSERT INTO ticket_embeddings
                (ticket_id, chunk_index, embedded_text, embedding, metadata, updated_at)
            VALUES (%s, %s, %s, %s, %s, NOW())
            ON CONFLICT (ticket_id, chunk_index) DO UPDATE SET
                embedded_text = EXCLUDED.embedded_text,
                embedding = EXCLUDED.embedding,
                metadata = EXCLUDED.metadata,
                updated_at = NOW()
            """,
            (ticket_id, idx, chunk_str, vec.tolist(), Jsonb(emb_meta)),
        )
    return len(chunks)


def sync_ticket_sequence() -> int:
    """Ensure ticket_id_seq is at least MAX(ticket_id) so the next ID never collides."""
    with get_conn(register_pgvector=False) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COALESCE(MAX(ticket_id), 0) AS max_id FROM tickets")
            max_id = int(cur.fetchone()["max_id"])
            if max_id > 0:
                cur.execute("SELECT setval('ticket_id_seq', %s, true)", (max_id,))
            else:
                cur.execute("SELECT setval('ticket_id_seq', 1, false)")
            return max_id


def create_ticket(
    *,
    subject: str,
    description: str,
    product_area: str,
    priority: str = "Medium",
    issue_type: str | None = None,
    assignee: str | None = None,
    source: str = "app",
    changed_by: str = "support_agent",
    created_at: datetime | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create a ticket via ticket_id_seq, log creation history, and upsert its vector."""
    clean_subject = (subject or "").strip()
    clean_desc = (description or "").strip()
    clean_area = (product_area or "").strip() or "other"
    clean_priority = (priority or "Medium").strip()
    clean_assignee = (assignee or "").strip() or load_settings().default_assignee

    if not clean_subject:
        raise ValueError("Subject is required.")
    if not clean_desc:
        raise ValueError("Description is required.")
    if clean_priority not in PRIORITIES:
        raise ValueError(f"Priority must be one of: {', '.join(PRIORITIES)}.")

    meta = dict(extra_metadata or {})
    status = "Open"

    with get_conn() as conn:
        with conn.cursor() as cur:
            # Always keep sequence ahead of MAX(ticket_id) before allocating
            cur.execute(
                """
                INSERT INTO tickets (
                    subject, description, product_area, issue_type,
                    priority, status, assignee, source, metadata,
                    created_at, updated_at
                )
                VALUES (
                    %s, %s, %s, %s,
                    %s, %s, %s, %s, %s,
                    COALESCE(%s, NOW()), COALESCE(%s, NOW())
                )
                RETURNING *
                """,
                (
                    clean_subject,
                    clean_desc,
                    clean_area,
                    (issue_type or "").strip() or None,
                    clean_priority,
                    status,
                    clean_assignee,
                    source,
                    Jsonb(meta),
                    created_at,
                    created_at,
                ),
            )
            ticket = dict(cur.fetchone())
            ticket_id = int(ticket["ticket_id"])

            cur.execute(
                """
                INSERT INTO ticket_history
                    (ticket_id, field_changed, old_value, new_value, note, changed_by, changed_at)
                VALUES (%s, %s, %s, %s, %s, %s, COALESCE(%s, NOW()))
                """,
                (
                    ticket_id,
                    "created",
                    None,
                    status,
                    f"Ticket created in '{clean_area}' with priority '{clean_priority}'.",
                    changed_by,
                    created_at,
                ),
            )

            chunk_count = _upsert_ticket_embeddings(
                cur,
                ticket_id=ticket_id,
                subject=clean_subject,
                description=clean_desc,
                product_area=clean_area,
                priority=clean_priority,
                status=status,
                resolution_note=None,
            )

    ticket["embedding_chunks"] = chunk_count
    return ticket


def get_ticket_history(ticket_id: int) -> list[dict[str, Any]]:
    """Return timestamped audit history for a ticket (newest first)."""
    return fetch_all(
        """
        SELECT history_id, ticket_id, field_changed, old_value, new_value,
               note, changed_by, changed_at
        FROM ticket_history
        WHERE ticket_id = %s
        ORDER BY changed_at DESC, history_id DESC
        """,
        (ticket_id,),
    )


def get_ticket(ticket_id: int) -> dict[str, Any] | None:
    """Fetch a single ticket with its embedding chunk count and full history."""
    row = fetch_one(
        """
        SELECT
            t.*,
            (SELECT COUNT(*) FROM ticket_embeddings te WHERE te.ticket_id = t.ticket_id) AS embedding_chunks,
            (SELECT MAX(te.updated_at) FROM ticket_embeddings te WHERE te.ticket_id = t.ticket_id) AS embedding_updated_at
        FROM tickets t
        WHERE t.ticket_id = %s
        """,
        (ticket_id,),
    )
    if not row:
        return None
    ticket = dict(row)
    ticket["history"] = get_ticket_history(ticket_id)
    ticket["latest_update"] = ticket["history"][0] if ticket["history"] else None
    return ticket


def update_ticket(
    ticket_id: int,
    *,
    new_status: str | None = None,
    new_assignee: str | None = None,
    new_priority: str | None = None,
    note: str | None = None,
    resolution_note: str | None = None,
    changed_by: str = "support_agent",
) -> dict[str, Any]:
    """Update a ticket with strict transition checks, audit logging, and vector refresh."""
    clean_note = (note or "").strip() or None
    clean_res = (resolution_note or "").strip() or None

    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT * FROM tickets WHERE ticket_id = %s FOR UPDATE", (ticket_id,))
            existing = cur.fetchone()
            if not existing:
                raise TicketNotFoundError(f"Ticket #{ticket_id} not found.")

            cur_status = existing["status"]
            cur_assignee = existing["assignee"]
            cur_priority = existing["priority"]
            cur_res = existing["resolution_note"]

            target_status = (new_status or cur_status).strip()
            validate_status_transition(cur_status, target_status)

            target_assignee = (
                cur_assignee if new_assignee is None else (new_assignee.strip() or load_settings().default_assignee)
            )
            target_priority = cur_priority if new_priority is None else new_priority.strip()
            if target_priority not in PRIORITIES:
                raise ValueError(f"Priority must be one of: {', '.join(PRIORITIES)}.")

            target_res = clean_res if clean_res is not None else cur_res

            # Collect every individual field change for the audit log
            changes: list[tuple[str, str | None, str | None, str | None]] = []
            if target_status != cur_status:
                changes.append(("status", cur_status, target_status, clean_note))
            if target_assignee != cur_assignee:
                changes.append(("assignee", cur_assignee, target_assignee, clean_note))
            if target_priority != cur_priority:
                changes.append(("priority", cur_priority, target_priority, clean_note))
            if clean_res is not None and clean_res != (cur_res or ""):
                changes.append(("resolution_note", cur_res, clean_res, clean_note))
            # If user added a note without changing status/assignee/priority/resolution
            if not changes and clean_note:
                changes.append(("note", None, None, clean_note))

            if not changes:
                # Nothing changed; still return current ticket cleanly
                cur.execute(
                    "SELECT COUNT(*) AS cnt FROM ticket_embeddings WHERE ticket_id = %s",
                    (ticket_id,),
                )
                ticket = dict(existing)
                ticket["embedding_chunks"] = int(cur.fetchone()["cnt"])
                ticket["changes_logged"] = 0
                return ticket

            resolved_at_sql = "NOW()" if (target_status == "Resolved" and cur_status != "Resolved") else "resolved_at"
            closed_at_sql = "NOW()" if (target_status == "Closed" and cur_status != "Closed") else "closed_at"

            cur.execute(
                f"""
                UPDATE tickets
                SET status = %s,
                    assignee = %s,
                    priority = %s,
                    resolution_note = %s,
                    resolved_at = {resolved_at_sql},
                    closed_at = {closed_at_sql},
                    updated_at = NOW()
                WHERE ticket_id = %s
                RETURNING *
                """,
                (
                    target_status,
                    target_assignee,
                    target_priority,
                    target_res,
                    ticket_id,
                ),
            )
            updated = dict(cur.fetchone())

            for field_changed, old_val, new_val, entry_note in changes:
                cur.execute(
                    """
                    INSERT INTO ticket_history
                        (ticket_id, field_changed, old_value, new_value, note, changed_by, changed_at)
                    VALUES (%s, %s, %s, %s, %s, %s, NOW())
                    """,
                    (ticket_id, field_changed, old_val, new_val, entry_note, changed_by),
                )

            # Refresh vector text + metadata on every update (powers Self-Learning on Resolve!)
            chunk_count = _upsert_ticket_embeddings(
                cur,
                ticket_id=ticket_id,
                subject=updated["subject"],
                description=updated["description"],
                product_area=updated["product_area"],
                priority=updated["priority"],
                status=updated["status"],
                resolution_note=updated["resolution_note"],
            )

    updated["embedding_chunks"] = chunk_count
    updated["changes_logged"] = len(changes)
    return updated


def list_recent_tickets(limit: int = 20, status_filter: str | None = None) -> list[dict[str, Any]]:
    """Return most recently updated tickets for the overview table."""
    if status_filter and status_filter in STATUS_ORDER:
        return fetch_all(
            """
            SELECT ticket_id, external_id, subject, product_area, priority,
                   status, assignee, source, updated_at
            FROM tickets
            WHERE status = %s
            ORDER BY updated_at DESC, ticket_id DESC
            LIMIT %s
            """,
            (status_filter, limit),
        )
    return fetch_all(
        """
        SELECT ticket_id, external_id, subject, product_area, priority,
               status, assignee, source, updated_at
        FROM tickets
        ORDER BY updated_at DESC, ticket_id DESC
        LIMIT %s
        """,
        (limit,),
    )


def get_ticket_stats() -> dict[str, Any]:
    """Return counts by status, max ticket ID, and next sequence ID."""
    totals = fetch_one(
        """
        SELECT
            COUNT(*) AS total_tickets,
            COALESCE(MAX(ticket_id), 0) AS max_ticket_id,
            (SELECT last_value FROM ticket_id_seq) AS seq_last_value,
            (SELECT is_called FROM ticket_id_seq) AS seq_is_called,
            (SELECT COUNT(*) FROM ticket_embeddings) AS total_ticket_vectors,
            (SELECT COUNT(*) FROM kb_chunks) AS total_kb_chunks
        FROM tickets
        """
    )
    by_status = fetch_all(
        """
        SELECT status, COUNT(*) AS count
        FROM tickets
        GROUP BY status
        ORDER BY status
        """
    )
    last_val = int(totals["seq_last_value"])
    is_called = bool(totals["seq_is_called"])
    next_id = last_val + 1 if is_called else last_val
    return {
        "total_tickets": int(totals["total_tickets"]),
        "max_ticket_id": int(totals["max_ticket_id"]),
        "next_ticket_id": next_id,
        "total_ticket_vectors": int(totals["total_ticket_vectors"]),
        "total_kb_chunks": int(totals["total_kb_chunks"]),
        "by_status": {row["status"]: int(row["count"]) for row in by_status},
    }
