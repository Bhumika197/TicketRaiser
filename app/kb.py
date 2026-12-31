"""In-app Knowledge Base management: list, add, update, chunk, embed, and upsert into Neon.

Uses parameterized SQL and the exact same chunker + FastEmbed model as scripts/ingest_kb.py.
"""

from __future__ import annotations

import re
from typing import Any

from psycopg.types.json import Jsonb

from app.db import fetch_all, get_conn
from app.embeddings import (
    DEFAULT_DOC_OVERLAP_WORDS,
    DEFAULT_MAX_WORDS,
    chunk_text,
    embed_texts,
)


def _normalize_doc_name(raw_name: str) -> str:
    name = (raw_name or "").strip().lower().replace(" ", "_")
    name = re.sub(r"[^a-z0-9_.-]", "", name)
    if not name:
        raise ValueError("Document filename is required (e.g., vpn_setup_guide.md).")
    if not name.endswith(".md"):
        name = f"{name}.md"
    return name


def list_kb_documents() -> list[dict[str, Any]]:
    """List all help documents stored in Neon along with their chunk counts."""
    return fetch_all(
        """
        SELECT
            d.doc_id,
            d.doc_name,
            d.title,
            d.product_area,
            d.content,
            d.created_at,
            d.updated_at,
            COUNT(c.chunk_id) AS chunk_count
        FROM kb_documents d
        LEFT JOIN kb_chunks c ON c.doc_id = d.doc_id
        GROUP BY d.doc_id
        ORDER BY d.updated_at DESC, d.doc_name ASC
        """
    )


def upsert_kb_document(
    *,
    doc_name: str,
    title: str,
    product_area: str,
    content: str,
    max_words: int = DEFAULT_MAX_WORDS,
    overlap_words: int = DEFAULT_DOC_OVERLAP_WORDS,
) -> dict[str, Any]:
    """Create or update a help document, re-chunk with overlap, embed, and replace stale chunks."""
    clean_name = _normalize_doc_name(doc_name)
    clean_title = (title or "").strip()
    clean_area = (product_area or "general").strip() or "general"
    clean_content = (content or "").strip()

    if not clean_title:
        raise ValueError("Document title is required.")
    if len(clean_content) < 40:
        raise ValueError("Document content must be at least 40 characters.")

    chunks = chunk_text(clean_content, max_words=max_words, overlap_words=overlap_words)
    vectors = embed_texts(chunks)

    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO kb_documents (doc_name, title, product_area, content, updated_at)
                VALUES (%s, %s, %s, %s, NOW())
                ON CONFLICT (doc_name) DO UPDATE SET
                    title = EXCLUDED.title,
                    product_area = EXCLUDED.product_area,
                    content = EXCLUDED.content,
                    updated_at = NOW()
                RETURNING doc_id
                """,
                (clean_name, clean_title, clean_area, clean_content),
            )
            doc_id = int(cur.fetchone()["doc_id"])

            # Delete stale chunks if document shrank (prevents duplicate/orphaned chunks)
            cur.execute(
                "DELETE FROM kb_chunks WHERE doc_id = %s AND chunk_index >= %s",
                (doc_id, len(chunks)),
            )

            for idx, (text, vec) in enumerate(zip(chunks, vectors)):
                meta = {
                    "title": clean_title,
                    "product_area": clean_area,
                    "chunk_index": idx,
                    "total_chunks": len(chunks),
                    "word_count": len(text.split()),
                }
                cur.execute(
                    """
                    INSERT INTO kb_chunks
                        (doc_id, doc_name, chunk_index, chunk_text, embedding, metadata, created_at)
                    VALUES (%s, %s, %s, %s, %s, %s, NOW())
                    ON CONFLICT (doc_id, chunk_index) DO UPDATE SET
                        doc_name = EXCLUDED.doc_name,
                        chunk_text = EXCLUDED.chunk_text,
                        embedding = EXCLUDED.embedding,
                        metadata = EXCLUDED.metadata,
                        created_at = NOW()
                    """,
                    (doc_id, clean_name, idx, text, vec.tolist(), Jsonb(meta)),
                )

    return {
        "doc_id": doc_id,
        "doc_name": clean_name,
        "title": clean_title,
        "product_area": clean_area,
        "chunks": len(chunks),
        "words": len(clean_content.split()),
    }
