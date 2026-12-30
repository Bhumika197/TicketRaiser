"""Chunk, embed (FastEmbed all-MiniLM-L6-v2), and ingest the 3 sample KB docs into Neon."""

from __future__ import annotations

import sys
from pathlib import Path

from psycopg.types.json import Jsonb

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.db import DatabaseConfigError, get_conn, get_db_size_report  # noqa: E402
from app.embeddings import (  # noqa: E402
    DEFAULT_DOC_OVERLAP_WORDS,
    DEFAULT_MAX_WORDS,
    chunk_text,
    embed_texts,
)

KB_DIR = PROJECT_ROOT / "docs" / "kb"

# Explicit metadata for the 3 sample help documents
DOC_PRODUCT_AREA = {
    "login_mfa_troubleshooting.md": "login_auth",
    "billing_and_invoices.md": "billing",
    "api_and_data_export.md": "api_integration",
}


def _extract_title(markdown: str, fallback: str) -> str:
    for line in markdown.splitlines():
        stripped = line.strip()
        if stripped.startswith("# "):
            return stripped[2:].strip()
    return fallback


def ingest_kb_documents(
    kb_dir: Path = KB_DIR,
    max_words: int = DEFAULT_MAX_WORDS,
    overlap_words: int = DEFAULT_DOC_OVERLAP_WORDS,
) -> list[dict[str, object]]:
    """Read Markdown files from kb_dir, chunk with overlap, embed, and upsert to Neon."""
    md_files = sorted(kb_dir.glob("*.md"))
    if not md_files:
        raise FileNotFoundError(f"No .md help documents found in {kb_dir}")

    results: list[dict[str, object]] = []
    for path in md_files:
        doc_name = path.name
        content = path.read_text(encoding="utf-8")
        title = _extract_title(content, fallback=path.stem.replace("_", " ").title())
        product_area = DOC_PRODUCT_AREA.get(doc_name, "general")
        chunks = chunk_text(content, max_words=max_words, overlap_words=overlap_words)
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
                    (doc_name, title, product_area, content),
                )
                doc_id = cur.fetchone()["doc_id"]

                # Remove old chunks if document became shorter on re-ingestion
                cur.execute(
                    "DELETE FROM kb_chunks WHERE doc_id = %s AND chunk_index >= %s",
                    (doc_id, len(chunks)),
                )

                for idx, (text, vec) in enumerate(zip(chunks, vectors)):
                    meta = {
                        "title": title,
                        "product_area": product_area,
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
                        (doc_id, doc_name, idx, text, vec.tolist(), Jsonb(meta)),
                    )

        results.append(
            {
                "doc_name": doc_name,
                "title": title,
                "product_area": product_area,
                "chunks": len(chunks),
                "words": len(content.split()),
            }
        )
    return results


def main() -> int:
    print(f"Ingesting help documents from: {KB_DIR}")
    try:
        summary = ingest_kb_documents()
    except DatabaseConfigError as exc:
        print(f"\n[CONFIG NEEDED] {exc}")
        return 1
    except Exception as exc:
        print(f"\n[ERROR] KB ingestion failed: {exc}")
        return 1

    total_chunks = 0
    for row in summary:
        total_chunks += int(row["chunks"])
        print(
            f"  [OK] {row['doc_name']} | area={row['product_area']} | "
            f"words={row['words']} | chunks={row['chunks']}"
        )

    print(f"\nTotal: {len(summary)} documents, {total_chunks} embedded chunks stored in kb_chunks.")
    report = get_db_size_report()
    print(
        f"Database '{report['summary']['database_name']}' size: "
        f"{report['summary']['total_pretty']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
