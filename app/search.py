"""Semantic vector search over tickets and KB chunks using Neon pgvector.

All SQL uses psycopg parameterized placeholders (%s).
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from app.db import fetch_all, get_conn
from app.embeddings import embed_text

# Known synthetic non-fix resolutions discovered during CSV inspection
NON_ACTIONABLE_RESOLUTION_PATTERNS = (
    "no response from the customer",
    "closed without further action",
)

MIN_MEANINGFUL_RESOLUTION_CHARS = 15


def _search_tickets_by_vector(
    query_vec: np.ndarray,
    *,
    limit: int = 10,
    status_filter: str | None = None,
    product_area_filter: str | None = None,
    only_with_real_resolution: bool = False,
    exclude_ticket_id: int | None = None,
) -> list[dict[str, Any]]:
    """Find the most semantically similar tickets using cosine similarity (1 - <=>)."""
    vec_list = query_vec.tolist()
    conditions: list[str] = []
    params: list[Any] = [vec_list]

    if status_filter:
        conditions.append("t.status = %s")
        params.append(status_filter)
    if product_area_filter:
        conditions.append("t.product_area = %s")
        params.append(product_area_filter)
    if exclude_ticket_id is not None:
        conditions.append("t.ticket_id <> %s")
        params.append(exclude_ticket_id)
    if only_with_real_resolution:
        conditions.append("t.status = 'Resolved'")
        conditions.append("t.resolution_note IS NOT NULL")
        conditions.append("LENGTH(TRIM(t.resolution_note)) >= %s")
        params.append(MIN_MEANINGFUL_RESOLUTION_CHARS)
        for pat in NON_ACTIONABLE_RESOLUTION_PATTERNS:
            conditions.append("LOWER(t.resolution_note) NOT LIKE %s")
            params.append(f"%{pat}%")

    where_sql = f"WHERE {' AND '.join(conditions)}" if conditions else ""
    candidate_limit = max(limit * 3, 15)
    params.extend([vec_list, candidate_limit, limit])

    sql = f"""
        WITH ranked_chunks AS (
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
                t.created_at,
                t.updated_at,
                te.chunk_index,
                te.embedded_text AS matched_text,
                (1 - (te.embedding <=> %s::vector)) AS similarity
            FROM ticket_embeddings te
            JOIN tickets t ON t.ticket_id = te.ticket_id
            {where_sql}
            ORDER BY te.embedding <=> %s::vector
            LIMIT %s
        ),
        best_per_ticket AS (
            SELECT DISTINCT ON (ticket_id) *
            FROM ranked_chunks
            ORDER BY ticket_id, similarity DESC
        )
        SELECT *
        FROM best_per_ticket
        ORDER BY similarity DESC
        LIMIT %s
    """
    if conditions:
        with get_conn() as conn:
            with conn.cursor() as cur:
                # pgvector 0.8+ iterative scan prevents HNSW post-filtering from returning
                # empty results when many duplicate unfiltered vectors rank above matches.
                cur.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
                cur.execute("SET LOCAL hnsw.ef_search = 100")
                cur.execute(sql, params)
                rows = list(cur.fetchall())
    else:
        rows = fetch_all(sql, params)
    for row in rows:
        row["similarity"] = float(row["similarity"])
    return rows


def _search_kb_by_vector(
    query_vec: np.ndarray,
    *,
    limit: int = 3,
    product_area_filter: str | None = None,
) -> list[dict[str, Any]]:
    """Find the most semantically similar help document chunks."""
    vec_list = query_vec.tolist()
    conditions: list[str] = []
    params: list[Any] = [vec_list]

    if product_area_filter:
        conditions.append("d.product_area = %s")
        params.append(product_area_filter)

    where_sql = f"WHERE {' AND '.join(conditions)}" if conditions else ""
    params.extend([vec_list, limit])

    sql = f"""
        SELECT
            c.chunk_id,
            c.doc_id,
            c.doc_name,
            d.title AS doc_title,
            d.product_area,
            c.chunk_index,
            c.chunk_text,
            c.metadata,
            (1 - (c.embedding <=> %s::vector)) AS similarity
        FROM kb_chunks c
        JOIN kb_documents d ON d.doc_id = c.doc_id
        {where_sql}
        ORDER BY c.embedding <=> %s::vector
        LIMIT %s
    """
    if conditions:
        with get_conn() as conn:
            with conn.cursor() as cur:
                # pgvector 0.8+ iterative scan prevents HNSW post-filtering from returning
                # empty results when many duplicate unfiltered vectors rank above matches.
                cur.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
                cur.execute("SET LOCAL hnsw.ef_search = 100")
                cur.execute(sql, params)
                rows = list(cur.fetchall())
    else:
        rows = fetch_all(sql, params)
    for row in rows:
        row["similarity"] = float(row["similarity"])
    return rows


def search_tickets(
    query: str,
    *,
    limit: int = 10,
    status_filter: str | None = None,
    product_area_filter: str | None = None,
    only_with_real_resolution: bool = False,
    exclude_ticket_id: int | None = None,
) -> list[dict[str, Any]]:
    """Embed a natural-language query and search similar tickets."""
    clean_query = (query or "").strip()
    if not clean_query:
        return []
    qvec = embed_text(clean_query)
    return _search_tickets_by_vector(
        qvec,
        limit=limit,
        status_filter=status_filter,
        product_area_filter=product_area_filter,
        only_with_real_resolution=only_with_real_resolution,
        exclude_ticket_id=exclude_ticket_id,
    )


def search_kb_chunks(
    query: str,
    *,
    limit: int = 3,
    product_area_filter: str | None = None,
) -> list[dict[str, Any]]:
    """Embed a natural-language query and search overlapping KB doc chunks."""
    clean_query = (query or "").strip()
    if not clean_query:
        return []
    qvec = embed_text(clean_query)
    return _search_kb_by_vector(
        qvec,
        limit=limit,
        product_area_filter=product_area_filter,
    )


def retrieve_rag_context(
    query: str,
    *,
    top_k_tickets: int = 5,
    top_k_docs: int = 3,
    product_area_filter: str | None = None,
    exclude_ticket_id: int | None = None,
) -> dict[str, Any]:
    """Compute ONE query embedding and retrieve resolved tickets + KB chunks."""
    clean_query = (query or "").strip()
    if not clean_query:
        return {"query": "", "tickets": [], "docs": [], "max_similarity": 0.0}

    qvec = embed_text(clean_query)
    tickets = _search_tickets_by_vector(
        qvec,
        limit=top_k_tickets,
        product_area_filter=product_area_filter,
        only_with_real_resolution=True,
        exclude_ticket_id=exclude_ticket_id,
    )
    docs = _search_kb_by_vector(
        qvec,
        limit=top_k_docs,
        product_area_filter=product_area_filter,
    )
    scores = [r["similarity"] for r in tickets] + [r["similarity"] for r in docs]
    return {
        "query": clean_query,
        "tickets": tickets,
        "docs": docs,
        "max_similarity": max(scores) if scores else 0.0,
    }


def find_solve_before_submit_suggestions(
    subject: str,
    description: str,
    *,
    threshold: float = 0.42,
    top_k_tickets: int = 4,
    top_k_docs: int = 3,
    retrieve_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Suggest likely fixes before a user submits a new ticket (never auto-creates).

    Returns only resolved tickets with meaningful fixes and KB doc chunks above threshold.
    """
    combined = f"{(subject or '').strip()}\n{(description or '').strip()}".strip()
    if len(combined) < 10:
        return {
            "query": combined,
            "tickets": [],
            "docs": [],
            "max_similarity": 0.0,
            "threshold": threshold,
            "message": "Enter at least a short subject or description (10+ characters) to check for similar solutions.",
        }

    retriever = retrieve_fn or retrieve_rag_context
    ctx = retriever(
        combined,
        top_k_tickets=top_k_tickets,
        top_k_docs=top_k_docs,
    )
    tickets = [t for t in ctx.get("tickets", []) if float(t["similarity"]) >= threshold]
    docs = [d for d in ctx.get("docs", []) if float(d["similarity"]) >= threshold]
    max_sim = float(ctx.get("max_similarity", 0.0))

    return {
        "query": combined,
        "tickets": tickets,
        "docs": docs,
        "max_similarity": max_sim,
        "threshold": threshold,
        "message": (
            f"Found {len(tickets)} similar resolved ticket(s) and {len(docs)} help document section(s) above {threshold:.2f}."
            if (tickets or docs)
            else f"No resolved tickets or help docs met similarity threshold {threshold:.2f}. You can proceed to create the ticket."
        ),
    }
