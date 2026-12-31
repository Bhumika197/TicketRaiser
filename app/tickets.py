"""Ticket CRUD, sequence-backed IDs, strict status workflow, self-learning, and analytics.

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

# Meaningless resolution placeholders rejected for verified Self-Learning knowledge
MEANINGLESS_RESOLUTIONS = {
    "ok",
    "done",
    "fixed",
    "resolved",
    "closed",
    "n/a",
    "na",
    "none",
    "test",
    "sorted",
    "working",
    "no issue",
    "unknown",
}

NON_FIX_SUBSTRINGS = (
    "no response from the customer",
    "closed without further action",
)


class InvalidStatusTransitionError(ValueError):
    """Raised when attempting a disallowed ticket status jump."""


class TicketNotFoundError(LookupError):
    """Raised when no ticket exists for the requested ID."""


def is_meaningful_resolution(note: str | None, min_chars: int = 15, min_words: int = 3) -> bool:
    """Return True only when a resolution note contains useful, non-placeholder detail."""
    cleaned = " ".join((note or "").split()).strip()
    if len(cleaned) < min_chars:
        return False
    low = cleaned.lower().strip(".!?,;:")
    if low in MEANINGLESS_RESOLUTIONS:
        return False
    if any(sub in low for sub in NON_FIX_SUBSTRINGS):
        return False
    words = [w for w in low.split() if any(ch.isalnum() for ch in w)]
    return len(words) >= min_words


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
) -> tuple[int, bool]:
    """Embed ticket text (1 vector unless >180 words) and upsert into ticket_embeddings.

    Returns (chunk_count, has_verified_solution).
    """
    verified_solution = status == "Resolved" and is_meaningful_resolution(resolution_note)
    embedded_text = build_ticket_embedding_text(
        subject=subject,
        description=description,
        product_area=product_area,
        priority=priority,
        status=status,
        resolution_note=resolution_note if is_meaningful_resolution(resolution_note) else None,
    )
    chunks = chunk_ticket_text(embedded_text)
    vectors = embed_texts(chunks)

    # Delete stale extra chunks if an update shortened the text (prevents duplicate vectors)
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
            "has_verified_solution": verified_solution,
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
    return len(chunks), verified_solution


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
    if source not in ("app", "kaggle", "demo"):
        raise ValueError("Source must be one of: app, kaggle, demo.")

    meta = dict(extra_metadata or {})
    status = "Open"

    with get_conn() as conn:
        with conn.cursor() as cur:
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

            chunk_count, verified_solution = _upsert_ticket_embeddings(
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
    ticket["has_verified_solution"] = verified_solution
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
    """Fetch a single ticket with its embedding metadata and full history."""
    row = fetch_one(
        """
        SELECT
            t.*,
            (SELECT COUNT(*) FROM ticket_embeddings te WHERE te.ticket_id = t.ticket_id) AS embedding_chunks,
            (SELECT MAX(te.updated_at) FROM ticket_embeddings te WHERE te.ticket_id = t.ticket_id) AS embedding_updated_at,
            (SELECT BOOL_OR(COALESCE((te.metadata->>'has_verified_solution')::boolean, false))
             FROM ticket_embeddings te WHERE te.ticket_id = t.ticket_id) AS has_verified_solution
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
    """Update a ticket with strict transition checks, self-learning validation, audit log, and vector refresh."""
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
                cur_assignee
                if new_assignee is None
                else (new_assignee.strip() or load_settings().default_assignee)
            )
            target_priority = cur_priority if new_priority is None else new_priority.strip()
            if target_priority not in PRIORITIES:
                raise ValueError(f"Priority must be one of: {', '.join(PRIORITIES)}.")

            target_res = clean_res if clean_res is not None else cur_res

            # Self-learning guard: resolving requires a meaningful resolution note
            if target_status == "Resolved" and cur_status != "Resolved":
                if not is_meaningful_resolution(target_res):
                    raise ValueError(
                        "A meaningful resolution note (at least 15 characters and 3 words, "
                        "not a placeholder like 'ok' or 'fixed') is required when moving a ticket to Resolved."
                    )

            changes: list[tuple[str, str | None, str | None, str | None]] = []
            if target_status != cur_status:
                changes.append(("status", cur_status, target_status, clean_note))
            if target_assignee != cur_assignee:
                changes.append(("assignee", cur_assignee, target_assignee, clean_note))
            if target_priority != cur_priority:
                changes.append(("priority", cur_priority, target_priority, clean_note))
            if clean_res is not None and clean_res != (cur_res or ""):
                changes.append(("resolution_note", cur_res, clean_res, clean_note))
            if not changes and clean_note:
                changes.append(("note", None, None, clean_note))

            if not changes:
                cur.execute(
                    "SELECT COUNT(*) AS cnt FROM ticket_embeddings WHERE ticket_id = %s",
                    (ticket_id,),
                )
                ticket = dict(existing)
                ticket["embedding_chunks"] = int(cur.fetchone()["cnt"])
                ticket["changes_logged"] = 0
                ticket["has_verified_solution"] = (
                    existing["status"] == "Resolved" and is_meaningful_resolution(existing["resolution_note"])
                )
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

            chunk_count, verified_solution = _upsert_ticket_embeddings(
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
    updated["has_verified_solution"] = verified_solution
    return updated


def list_recent_tickets(
    limit: int = 25,
    status_filter: str | None = None,
    priority_filter: str | None = None,
    product_area_filter: str | None = None,
    source_filter: str | None = None,
) -> list[dict[str, Any]]:
    """Return most recently updated tickets matching optional filters."""
    conditions: list[str] = []
    params: list[Any] = []

    if status_filter and status_filter in STATUS_ORDER:
        conditions.append("status = %s")
        params.append(status_filter)
    if priority_filter and priority_filter in PRIORITIES:
        conditions.append("priority = %s")
        params.append(priority_filter)
    if product_area_filter:
        conditions.append("product_area = %s")
        params.append(product_area_filter)
    if source_filter and source_filter in ("app", "kaggle", "demo"):
        conditions.append("source = %s")
        params.append(source_filter)

    where_sql = f"WHERE {' AND '.join(conditions)}" if conditions else ""
    params.append(int(limit))

    return fetch_all(
        f"""
        SELECT ticket_id, external_id, subject, product_area, priority,
               status, assignee, source, created_at, updated_at
        FROM tickets
        {where_sql}
        ORDER BY updated_at DESC, ticket_id DESC
        LIMIT %s
        """,
        params,
    )


def list_workspace_canvas_tickets(
    status_filter: str | None = None,
    limit: int = 6,
) -> list[dict[str, Any]]:
    """Fetch representative real Neon tickets with real human & AI response counts."""
    conditions: list[str] = []
    params: list[Any] = []
    if status_filter and status_filter in STATUS_ORDER:
        conditions.append("t.status = %s")
        params.append(status_filter)

    where_sql = f"WHERE {' AND '.join(conditions)}" if conditions else ""
    params.append(int(limit))

    return fetch_all(
        f"""
        SELECT
            t.ticket_id,
            t.external_id,
            t.subject,
            t.description,
            t.product_area,
            t.priority,
            t.status,
            t.assignee,
            t.resolution_note,
            t.source,
            t.metadata,
            t.created_at,
            t.updated_at,
            (SELECT COUNT(*) FROM ticket_history h WHERE h.ticket_id = t.ticket_id) AS history_count,
            (SELECT COUNT(*) FROM ticket_history h
             WHERE h.ticket_id = t.ticket_id AND h.field_changed = 'ai_reply') AS ai_reply_count,
            (SELECT COUNT(*) FROM ticket_history h
             WHERE h.ticket_id = t.ticket_id AND h.field_changed NOT IN ('created', 'ai_reply')) AS human_reply_count
        FROM tickets t
        {where_sql}
        ORDER BY t.ticket_id DESC
        LIMIT %s
        """,
        params,
    )


def record_ai_reply_history(
    ticket_id: int,
    *,
    reply_text: str,
    provider: str | None,
    model: str | None,
) -> None:
    """Persist an AI-generated RAG reply in ticket_history (zero schema changes needed)."""
    clean_reply = (reply_text or "").strip()
    if not clean_reply:
        raise ValueError("AI reply text cannot be empty.")
    model_label = f"{provider or 'llm'}/{model or 'unknown'}"
    with get_conn(register_pgvector=False) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO ticket_history
                    (ticket_id, field_changed, old_value, new_value, note, changed_by, changed_at)
                VALUES (%s, 'ai_reply', NULL, %s, %s, 'ai_assistant', NOW())
                """,
                (int(ticket_id), model_label, clean_reply),
            )


def _build_table_filter_sql(
    *,
    query: str = "",
    status_filter: str | None = None,
    priority_filter: str | None = None,
    product_area_filter: str | None = None,
    source_filter: str | None = None,
) -> tuple[str, list[Any]]:
    conditions: list[str] = []
    params: list[Any] = []

    clean_q = (query or "").strip()
    if clean_q:
        clean_num = clean_q[2:] if clean_q.lower().startswith("t-") and clean_q[2:].isdigit() else clean_q
        if clean_num.isdigit():
            conditions.append("(t.ticket_id = %s OR LOWER(t.subject) LIKE %s OR LOWER(t.description) LIKE %s)")
            like_q = f"%{clean_q.lower()}%"
            params.extend([int(clean_num), like_q, like_q])
        else:
            like_q = f"%{clean_q.lower()}%"
            conditions.append(
                "(LOWER(COALESCE(t.external_id, '')) LIKE %s OR LOWER(t.subject) LIKE %s "
                "OR LOWER(t.description) LIKE %s OR LOWER(t.assignee) LIKE %s)"
            )
            params.extend([like_q, like_q, like_q, like_q])

    if status_filter and status_filter in STATUS_ORDER:
        conditions.append("t.status = %s")
        params.append(status_filter)
    if priority_filter and priority_filter in PRIORITIES:
        conditions.append("t.priority = %s")
        params.append(priority_filter)
    if product_area_filter:
        conditions.append("t.product_area = %s")
        params.append(product_area_filter)
    if source_filter and source_filter in ("app", "kaggle", "demo"):
        conditions.append("t.source = %s")
        params.append(source_filter)

    where_sql = f"WHERE {' AND '.join(conditions)}" if conditions else ""
    return where_sql, params


def count_table_tickets(
    *,
    query: str = "",
    status_filter: str | None = None,
    priority_filter: str | None = None,
    product_area_filter: str | None = None,
    source_filter: str | None = None,
) -> int:
    """Count total tickets matching directory search & filters for real pagination."""
    where_sql, params = _build_table_filter_sql(
        query=query,
        status_filter=status_filter,
        priority_filter=priority_filter,
        product_area_filter=product_area_filter,
        source_filter=source_filter,
    )
    row = fetch_one(f"SELECT COUNT(*) AS cnt FROM tickets t {where_sql}", params)
    return int(row["cnt"]) if row else 0


def search_table_tickets(
    *,
    query: str = "",
    status_filter: str | None = None,
    priority_filter: str | None = None,
    product_area_filter: str | None = None,
    source_filter: str | None = None,
    limit: int = 25,
    offset: int = 0,
) -> list[dict[str, Any]]:
    """Search, filter, and paginate tickets from Neon for the scrollable workspace table."""
    where_sql, params = _build_table_filter_sql(
        query=query,
        status_filter=status_filter,
        priority_filter=priority_filter,
        product_area_filter=product_area_filter,
        source_filter=source_filter,
    )
    params.extend([int(limit), max(int(offset), 0)])

    return fetch_all(
        f"""
        SELECT
            t.ticket_id,
            t.external_id,
            t.subject,
            t.product_area,
            t.priority,
            t.status,
            t.assignee,
            t.source,
            t.created_at,
            t.updated_at,
            (SELECT COUNT(*) FROM ticket_history h WHERE h.ticket_id = t.ticket_id) AS history_count
        FROM tickets t
        {where_sql}
        ORDER BY t.ticket_id DESC
        LIMIT %s OFFSET %s
        """,
        params,
    )


def list_solved_tickets_archive(limit: int = 25, only_meaningful: bool = True) -> list[dict[str, Any]]:
    """Fetch older Resolved/Closed tickets from Neon for the archive panel."""
    if only_meaningful:
        return fetch_all(
            """
            SELECT ticket_id, external_id, subject, description, product_area,
                   priority, status, assignee, resolution_note, source,
                   created_at, updated_at, resolved_at
            FROM tickets
            WHERE status IN ('Resolved', 'Closed')
              AND resolution_note IS NOT NULL
              AND LENGTH(TRIM(resolution_note)) >= 15
              AND LOWER(resolution_note) NOT LIKE %s
              AND LOWER(resolution_note) NOT LIKE %s
            ORDER BY COALESCE(resolved_at, updated_at) ASC, ticket_id ASC
            LIMIT %s
            """,
            ("%no response from the customer%", "%closed without further action%", int(limit)),
        )
    return fetch_all(
        """
        SELECT ticket_id, external_id, subject, description, product_area,
               priority, status, assignee, resolution_note, source,
               created_at, updated_at, resolved_at
        FROM tickets
        WHERE status IN ('Resolved', 'Closed')
        ORDER BY COALESCE(resolved_at, updated_at) ASC, ticket_id ASC
        LIMIT %s
        """,
        (int(limit),),
    )


def get_ticket_stats() -> dict[str, Any]:
    """Return counts by status, priority, product area, max ticket ID, and next sequence ID.

    Executes all 4 lightweight aggregates over ONE pooled connection to minimize latency.
    """
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    COUNT(*) AS total_tickets,
                    COALESCE(MAX(ticket_id), 0) AS max_ticket_id,
                    (SELECT last_value FROM ticket_id_seq) AS seq_last_value,
                    (SELECT is_called FROM ticket_id_seq) AS seq_is_called,
                    (SELECT COUNT(*) FROM ticket_embeddings) AS total_ticket_vectors,
                    (SELECT COUNT(*) FROM kb_chunks) AS total_kb_chunks,
                    (SELECT COUNT(*) FROM tickets WHERE source = 'demo') AS demo_tickets,
                    (SELECT COUNT(*) FROM ticket_embeddings
                     WHERE COALESCE((metadata->>'has_verified_solution')::boolean, false)) AS self_learned_vectors
                FROM tickets
                """
            )
            totals = cur.fetchone()

            cur.execute("SELECT status, COUNT(*) AS count FROM tickets GROUP BY status ORDER BY status")
            by_status = cur.fetchall()

            cur.execute("SELECT priority, COUNT(*) AS count FROM tickets GROUP BY priority ORDER BY priority")
            by_priority = cur.fetchall()

            cur.execute(
                "SELECT product_area, COUNT(*) AS count FROM tickets GROUP BY product_area ORDER BY count DESC"
            )
            by_area = cur.fetchall()

    last_val = int(totals["seq_last_value"])
    is_called = bool(totals["seq_is_called"])
    next_id = last_val + 1 if is_called else last_val
    return {
        "total_tickets": int(totals["total_tickets"]),
        "max_ticket_id": int(totals["max_ticket_id"]),
        "next_ticket_id": next_id,
        "total_ticket_vectors": int(totals["total_ticket_vectors"]),
        "total_kb_chunks": int(totals["total_kb_chunks"]),
        "demo_tickets": int(totals["demo_tickets"]),
        "self_learned_vectors": int(totals["self_learned_vectors"]),
        "by_status": {row["status"]: int(row["count"]) for row in by_status},
        "by_priority": {row["priority"]: int(row["count"]) for row in by_priority},
        "by_area": {row["product_area"]: int(row["count"]) for row in by_area},
    }
