"""Incident Radar — real vector-similarity clustering for incoming ticket spikes.

Clusters tickets strictly by cosine similarity of their 384-dim FastEmbed vectors
within a configurable time window (NOT by hardcoded keywords or category matching).

Includes an idempotent 5-ticket synthetic login demo generator and safe cleanup
that deletes ONLY records marked with source='demo' and the demo batch tag.
"""

from __future__ import annotations

from collections import Counter, deque
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
from psycopg.types.json import Jsonb

from app.db import fetch_all, get_conn
from app.tickets import create_ticket

DEMO_BATCH_TAG = "radar_login_demo_v1"

DEMO_LOGIN_TICKETS: list[dict[str, str]] = [
    {
        "subject": "SSO login returns 502 error after password entry",
        "description": "Users in our workspace cannot complete SSO login; after entering valid credentials the login page returns HTTP 502 Bad Gateway.",
        "product_area": "login_auth",
        "priority": "High",
    },
    {
        "subject": "Unable to sign in — SSO authentication gateway timing out",
        "description": "Multiple employees trying to sign in via SSO are stuck in a redirect loop and then hit a 502 authentication gateway timeout.",
        "product_area": "login_auth",
        "priority": "High",
    },
    {
        "subject": "Login page fails with HTTP 502 during SAML callback",
        "description": "When authenticating through SSO SAML login, the callback endpoint fails with HTTP 502 and users are bounced back to sign-in.",
        "product_area": "login_auth",
        "priority": "Urgent",
    },
    {
        "subject": "Team blocked from logging in — auth gateway 502 response",
        "description": "Nobody on our team can sign in this morning; valid SSO login attempts consistently return a 502 Bad Gateway error page.",
        "product_area": "login_auth",
        "priority": "High",
    },
    {
        "subject": "Web login broken after SSO redirect returns 502",
        "description": "After approving our SSO login prompt, the web app fails to authenticate the session and displays an HTTP 502 error.",
        "product_area": "login_auth",
        "priority": "High",
    },
]


def _to_float32_array(raw_embedding: Any) -> np.ndarray:
    """Convert pgvector Vector, list, tuple, or ndarray into a 1D float32 array."""
    if hasattr(raw_embedding, "to_numpy"):
        return np.asarray(raw_embedding.to_numpy(), dtype=np.float32)
    if hasattr(raw_embedding, "to_list"):
        return np.asarray(raw_embedding.to_list(), dtype=np.float32)
    if isinstance(raw_embedding, str):
        cleaned = raw_embedding.strip().strip("[]")
        return np.fromstring(cleaned, sep=",", dtype=np.float32)
    return np.asarray(raw_embedding, dtype=np.float32)


def cluster_tickets_by_similarity(
    records: list[dict[str, Any]],
    *,
    min_tickets: int = 3,
    similarity_threshold: float = 0.72,
) -> list[dict[str, Any]]:
    """Group ticket records into clusters using cosine similarity BFS connected components.

    Each record must include:
        ticket_id, subject, description, product_area, status, priority,
        source, created_at, embedding (list/ndarray/pgvector.Vector of floats).
    Pure function — fully unit-testable without a database!
    """
    if not records or min_tickets < 2:
        return []

    n = len(records)
    vecs = np.vstack([_to_float32_array(r["embedding"]) for r in records])
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    vecs_norm = vecs / norms

    sim_matrix = vecs_norm @ vecs_norm.T

    visited = [False] * n
    clusters: list[dict[str, Any]] = []

    for start in range(n):
        if visited[start]:
            continue
        queue: deque[int] = deque([start])
        visited[start] = True
        component: list[int] = []

        while queue:
            idx = queue.popleft()
            component.append(idx)
            for nb in range(n):
                if not visited[nb] and float(sim_matrix[idx, nb]) >= similarity_threshold:
                    visited[nb] = True
                    queue.append(nb)

        if len(component) < min_tickets:
            continue

        members = [records[i] for i in component]
        members.sort(key=lambda r: r.get("created_at") or datetime.min.replace(tzinfo=timezone.utc))

        comp_vecs = vecs_norm[component]
        centroid = comp_vecs.mean(axis=0)
        c_norm = float(np.linalg.norm(centroid))
        if c_norm > 0:
            centroid = centroid / c_norm

        area_counts = Counter(m.get("product_area") or "other" for m in members)
        top_area, top_area_count = area_counts.most_common(1)[0]

        timestamps = [m["created_at"] for m in members if m.get("created_at") is not None]
        first_at = min(timestamps) if timestamps else None
        last_at = max(timestamps) if timestamps else None

        # Pairwise similarities inside cluster (avg similarity to centroid)
        member_payload = []
        for idx in component:
            rec = records[idx]
            sim_to_centroid = float(vecs_norm[idx] @ centroid)
            member_payload.append(
                {
                    "ticket_id": int(rec["ticket_id"]),
                    "subject": rec.get("subject", ""),
                    "description": rec.get("description", ""),
                    "product_area": rec.get("product_area", "other"),
                    "status": rec.get("status", "Open"),
                    "priority": rec.get("priority", "Medium"),
                    "source": rec.get("source", "app"),
                    "created_at": rec.get("created_at"),
                    "similarity_score": round(sim_to_centroid, 4),
                }
            )

        member_payload.sort(key=lambda x: x["ticket_id"])
        rep = max(member_payload, key=lambda x: x["similarity_score"])
        has_demo = any(m["source"] == "demo" for m in member_payload)

        clusters.append(
            {
                "title": f"Incident Spike: {rep['subject'][:72]}",
                "summary": rep["description"],
                "product_area": top_area,
                "product_area_count": top_area_count,
                "ticket_count": len(member_payload),
                "first_ticket_at": first_at,
                "last_ticket_at": last_at,
                "avg_similarity": round(
                    sum(m["similarity_score"] for m in member_payload) / len(member_payload), 4
                ),
                "centroid_embedding": centroid.astype(np.float32),
                "contains_demo": has_demo,
                "tickets": member_payload,
            }
        )

    clusters.sort(key=lambda c: (c["ticket_count"], c["avg_similarity"]), reverse=True)
    return clusters


def fetch_recent_ticket_vectors(window_minutes: int, limit: int = 500) -> list[dict[str, Any]]:
    """Fetch tickets and their primary (chunk_index=0) vector inside the time window."""
    cutoff = datetime.now(timezone.utc) - timedelta(minutes=int(window_minutes))
    return fetch_all(
        """
        SELECT
            t.ticket_id,
            t.subject,
            t.description,
            t.product_area,
            t.status,
            t.priority,
            t.source,
            t.created_at,
            te.embedding
        FROM tickets t
        JOIN ticket_embeddings te
          ON te.ticket_id = t.ticket_id
         AND te.chunk_index = 0
        WHERE t.created_at >= %s
        ORDER BY t.created_at DESC
        LIMIT %s
        """,
        (cutoff, int(limit)),
    )


def detect_and_save_incidents(
    *,
    window_minutes: int = 60,
    min_tickets: int = 3,
    similarity_threshold: float = 0.72,
) -> dict[str, Any]:
    """Scan recent tickets in Neon, cluster by cosine similarity, and persist active incidents."""
    records = fetch_recent_ticket_vectors(window_minutes=window_minutes)
    clusters = cluster_tickets_by_similarity(
        records,
        min_tickets=min_tickets,
        similarity_threshold=similarity_threshold,
    )

    saved_incidents: list[dict[str, Any]] = []
    if clusters:
        with get_conn() as conn:
            with conn.cursor() as cur:
                # Replace stale Active snapshots for this scan while keeping Resolved history
                cur.execute("DELETE FROM incidents WHERE status = 'Active'")

                for cluster in clusters:
                    cur.execute(
                        """
                        INSERT INTO incidents (
                            title, summary, product_area, status,
                            ticket_count, window_minutes, similarity_threshold,
                            centroid_embedding, first_ticket_at, last_ticket_at,
                            created_at, updated_at
                        )
                        VALUES (%s, %s, %s, 'Active', %s, %s, %s, %s, %s, %s, NOW(), NOW())
                        RETURNING incident_id
                        """,
                        (
                            cluster["title"],
                            cluster["summary"],
                            cluster["product_area"],
                            cluster["ticket_count"],
                            int(window_minutes),
                            float(similarity_threshold),
                            cluster["centroid_embedding"].tolist(),
                            cluster["first_ticket_at"],
                            cluster["last_ticket_at"],
                        ),
                    )
                    incident_id = int(cur.fetchone()["incident_id"])
                    cluster["incident_id"] = incident_id

                    for member in cluster["tickets"]:
                        cur.execute(
                            """
                            INSERT INTO incident_tickets
                                (incident_id, ticket_id, similarity_score, added_at)
                            VALUES (%s, %s, %s, NOW())
                            ON CONFLICT (incident_id, ticket_id) DO NOTHING
                            """,
                            (incident_id, member["ticket_id"], member["similarity_score"]),
                        )
                    saved_incidents.append(cluster)

    return {
        "scanned_tickets": len(records),
        "window_minutes": int(window_minutes),
        "min_tickets": int(min_tickets),
        "similarity_threshold": float(similarity_threshold),
        "incidents": saved_incidents,
    }


def get_existing_demo_ticket_ids(batch_tag: str = DEMO_BATCH_TAG) -> list[int]:
    """Return IDs of synthetic demo tickets currently present for batch_tag."""
    rows = fetch_all(
        """
        SELECT ticket_id
        FROM tickets
        WHERE source = 'demo'
          AND metadata->>'demo_batch' = %s
        ORDER BY ticket_id ASC
        """,
        (batch_tag,),
    )
    return [int(r["ticket_id"]) for r in rows]


def seed_login_demo_tickets(batch_tag: str = DEMO_BATCH_TAG) -> dict[str, Any]:
    """Create 5 clearly marked synthetic login tickets ONCE (idempotent).

    Prevents duplicate insertions if clicked repeatedly.
    """
    existing_ids = get_existing_demo_ticket_ids(batch_tag=batch_tag)
    if existing_ids:
        return {
            "created": False,
            "ticket_ids": existing_ids,
            "message": (
                f"Demo batch '{batch_tag}' already exists ({len(existing_ids)} synthetic tickets: "
                f"{', '.join(f'#{i}' for i in existing_ids)}). Skipped duplicate insertion."
            ),
        }

    now = datetime.now(timezone.utc)
    created_ids: list[int] = []
    for idx, spec in enumerate(DEMO_LOGIN_TICKETS):
        ts = now - timedelta(minutes=(len(DEMO_LOGIN_TICKETS) - idx) * 2)
        ticket = create_ticket(
            subject=spec["subject"],
            description=spec["description"],
            product_area=spec["product_area"],
            priority=spec["priority"],
            issue_type="account_access",
            assignee="Unassigned",
            source="demo",
            changed_by="radar_demo_seed",
            created_at=ts,
            extra_metadata={
                "synthetic_demo": True,
                "demo_batch": batch_tag,
                "demo_note": "Created specifically to demonstrate Incident Radar vector clustering.",
            },
        )
        created_ids.append(int(ticket["ticket_id"]))

    return {
        "created": True,
        "ticket_ids": created_ids,
        "message": (
            f"Created {len(created_ids)} synthetic demo login tickets: "
            f"{', '.join(f'#{i}' for i in created_ids)}."
        ),
    }


def cleanup_login_demo_tickets(batch_tag: str = DEMO_BATCH_TAG) -> dict[str, Any]:
    """Safely delete ONLY synthetic demo tickets matching batch_tag (never real tickets)."""
    with get_conn(register_pgvector=False) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                DELETE FROM tickets
                WHERE source = 'demo'
                  AND metadata->>'demo_batch' = %s
                RETURNING ticket_id
                """,
                (batch_tag,),
            )
            deleted_ids = [int(r["ticket_id"]) for r in cur.fetchall()]

            # Clean up any active incidents that became empty after removing demo tickets
            cur.execute(
                """
                DELETE FROM incidents i
                WHERE i.status = 'Active'
                  AND NOT EXISTS (
                      SELECT 1 FROM incident_tickets it WHERE it.incident_id = i.incident_id
                  )
                """
            )
            removed_incidents = cur.rowcount

    return {
        "deleted_count": len(deleted_ids),
        "deleted_ticket_ids": deleted_ids,
        "removed_empty_incidents": removed_incidents,
        "message": (
            f"Removed {len(deleted_ids)} synthetic demo ticket(s) "
            f"(and {removed_incidents} empty incident alert(s)). Real tickets untouched."
        ),
    }
