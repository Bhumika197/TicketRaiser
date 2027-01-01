"""Local bulk CSV inspector, FastEmbed embedder, and Neon PostgreSQL loader.

Replaces the one-time Google Colab notebook so new ticket datasets can be
inspected, embedded (all-MiniLM-L6-v2 via FastEmbed ONNX — no PyTorch), and
loaded directly from Python with zero Colab dependency.

Examples:
    # 1. Inspect columns and resolution text quality (does NOT write to Neon):
    python scripts/load_and_embed.py --csv data/tickets.csv --inspect-only

    # 2. Load the first 10,000 rows safely (default):
    python scripts/load_and_embed.py --csv data/tickets.csv --limit 10000

    # 3. Load remaining rows or a custom-schema CSV:
    python scripts/load_and_embed.py --csv data/new_tickets.csv --column-map my_map.json --full
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from psycopg.types.json import Jsonb

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.db import DatabaseConfigError, get_conn, get_db_size_report  # noqa: E402
from app.embeddings import (  # noqa: E402
    build_ticket_embedding_text,
    chunk_ticket_text,
    embed_texts,
)
from app.tickets import is_meaningful_resolution  # noqa: E402

# Verified mapping for Kaggle: ahsanneural/synthetic-it-support-tickets
DEFAULT_COLUMN_MAP: dict[str, str | None] = {
    "external_id": "ticket_id",
    "subject": None,  # derived from initial_message when absent
    "description": "initial_message",
    "product_area": "product_area",
    "issue_type": "issue_type",
    "priority": "priority",
    "status": "status",
    "assignee": None,  # defaults to 'Unassigned' when absent
    "resolution_note": "resolution_summary",
    "created_at": "created_at",
}

REQUIRED_MAP_KEYS = ("description", "product_area")
NEON_FREE_LIMIT_MB = 1024.0


def normalize_status(raw: Any) -> str:
    s = str(raw or "").strip().lower().replace("-", "_").replace(" ", "_")
    if s in ("open", "new", "pending"):
        return "Open"
    if s in ("in_progress", "on_hold", "working", "investigating", "waiting"):
        return "In Progress"
    if s in ("resolved", "solved", "fixed"):
        return "Resolved"
    if s in ("closed", "closed_no_action", "cancelled", "canceled", "done"):
        return "Closed"
    return "Open"


def normalize_priority(raw: Any) -> str:
    s = str(raw or "").strip().lower()
    mapping = {
        "low": "Low",
        "medium": "Medium",
        "med": "Medium",
        "high": "High",
        "urgent": "Urgent",
        "critical": "Urgent",
    }
    return mapping.get(s, "Medium")


def derive_subject(text: str, max_len: int = 80) -> str:
    first_line = " ".join(str(text or "").strip().splitlines()).strip()
    if not first_line:
        return "Support Ticket"
    sentence = re.split(r"(?<=[.!?])\s+", first_line, maxsplit=1)[0]
    if len(sentence) <= max_len:
        return sentence
    return sentence[:max_len].rstrip() + "..."


def parse_numeric_id(external_id: str | None, fallback_idx: int) -> int:
    if external_id:
        digits = re.findall(r"\d+", str(external_id))
        if digits:
            val = int(digits[-1])
            if val > 0:
                return val
    return fallback_idx


def parse_timestamp(raw: Any) -> datetime | None:
    text = str(raw or "").strip()
    if not text:
        return None
    normalized = text.replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(normalized)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def validate_column_map(column_map: dict[str, str | None], csv_columns: list[str]) -> None:
    """Ensure required keys are mapped and every mapped column exists in the CSV."""
    for req in REQUIRED_MAP_KEYS:
        if not column_map.get(req):
            raise ValueError(f"column_map['{req}'] must be set to a real CSV column name.")
    col_set = set(csv_columns)
    for key, col_name in column_map.items():
        if col_name is not None and col_name not in col_set:
            raise KeyError(
                f"column_map['{key}'] = '{col_name}' is not in CSV columns: {csv_columns}"
            )


def load_column_map(map_path: Path | None) -> dict[str, str | None]:
    if map_path is None:
        return dict(DEFAULT_COLUMN_MAP)
    data = json.loads(map_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {map_path}")
    merged = dict(DEFAULT_COLUMN_MAP)
    for key, val in data.items():
        merged[str(key)] = None if val is None else str(val).strip()
    return merged


def inspect_csv_file(csv_path: Path, sample_rows: int = 3) -> dict[str, Any]:
    """Stream-inspect a CSV file: columns, missing %, unique counts, and text repetition."""
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        columns = list(reader.fieldnames or [])
        if not columns:
            raise ValueError(f"No header columns found in {csv_path}")

        non_null = {c: 0 for c in columns}
        unique_vals: dict[str, set[str]] = {c: set() for c in columns}
        text_cols = [
            c for c in columns
            if any(k in c.lower() for k in ("resolv", "resolut", "reply", "summary", "solution", "note"))
        ]
        text_counters: dict[str, Counter[str]] = {c: Counter() for c in text_cols}
        samples: list[dict[str, str]] = []
        total_rows = 0

        for row in reader:
            total_rows += 1
            if len(samples) < sample_rows:
                samples.append(dict(row))
            for c in columns:
                val = (row.get(c) or "").strip()
                if val:
                    non_null[c] += 1
                    unique_vals[c].add(val)
                    if c in text_counters:
                        text_counters[c][val] += 1

    column_summary = []
    for c in columns:
        nn = non_null[c]
        missing_pct = round((1.0 - (nn / max(total_rows, 1))) * 100.0, 2)
        column_summary.append(
            {
                "column": c,
                "non_null": nn,
                "missing_pct": missing_pct,
                "unique_values": len(unique_vals[c]),
            }
        )

    repetition = {}
    for c in text_cols:
        nn = non_null[c]
        uniq = len(unique_vals[c])
        dup_pct = round((1.0 - (uniq / max(nn, 1))) * 100.0, 2) if nn else 0.0
        repetition[c] = {
            "non_empty": nn,
            "missing_pct": round((1.0 - (nn / max(total_rows, 1))) * 100.0, 2),
            "unique_values": uniq,
            "duplication_pct": dup_pct,
            "top_5": text_counters[c].most_common(5),
        }

    return {
        "total_rows": total_rows,
        "columns": columns,
        "column_summary": column_summary,
        "repetition": repetition,
        "samples": samples,
    }


def _clean_cell(row: dict[str, Any], col_name: str | None) -> str:
    if not col_name:
        return ""
    val = row.get(col_name)
    return "" if val is None else str(val).strip()


def prepare_ticket_row(
    row: dict[str, Any],
    abs_idx: int,
    column_map: dict[str, str | None],
    extra_cols: list[str],
    source: str = "kaggle",
) -> tuple[tuple[Any, ...], list[tuple[int, int, str, dict[str, Any]]]]:
    """Map one CSV row into a tickets INSERT tuple and its embedding chunk specs."""
    external_id = _clean_cell(row, column_map.get("external_id")) or None
    ticket_id = parse_numeric_id(external_id, abs_idx)

    description = _clean_cell(row, column_map.get("description")) or "(No description provided)"
    raw_subject = _clean_cell(row, column_map.get("subject"))
    subject = raw_subject or derive_subject(description)

    product_area = _clean_cell(row, column_map.get("product_area")) or "general"
    issue_type = _clean_cell(row, column_map.get("issue_type")) or None
    priority = normalize_priority(_clean_cell(row, column_map.get("priority")))
    raw_status = _clean_cell(row, column_map.get("status"))
    status = normalize_status(raw_status)
    assignee = _clean_cell(row, column_map.get("assignee")) or "Unassigned"
    resolution_note = _clean_cell(row, column_map.get("resolution_note")) or None
    created_at = parse_timestamp(_clean_cell(row, column_map.get("created_at")))

    meta: dict[str, Any] = {
        c: (_clean_cell(row, c) or None) for c in extra_cols
    }
    if raw_status:
        meta["original_status"] = raw_status

    ticket_tuple = (
        ticket_id,
        external_id,
        subject,
        description,
        product_area,
        issue_type,
        priority,
        status,
        assignee,
        resolution_note,
        source,
        Jsonb(meta),
        created_at,
        created_at,
    )

    emb_text = build_ticket_embedding_text(
        subject=subject,
        description=description,
        product_area=product_area,
        priority=priority,
        status=status,
        resolution_note=resolution_note,
    )
    chunks = chunk_ticket_text(emb_text)
    has_verified = status in ("Resolved", "Closed") and is_meaningful_resolution(resolution_note)

    chunk_specs = [
        (
            ticket_id,
            c_idx,
            c_text,
            {
                "status": status,
                "product_area": product_area,
                "priority": priority,
                "has_resolution": bool(resolution_note),
                "has_verified_solution": has_verified,
                "total_chunks": len(chunks),
            },
        )
        for c_idx, c_text in enumerate(chunks)
    ]
    return ticket_tuple, chunk_specs


def _embed_with_cache(
    texts: list[str],
    cache: dict[str, np.ndarray],
) -> list[np.ndarray]:
    """Embed only unseen unique strings, reusing cached unit-norm vectors."""
    missing = list(dict.fromkeys(t for t in texts if t not in cache))
    if missing:
        chunk_size = 128
        for i in range(0, len(missing), chunk_size):
            batch = missing[i : i + chunk_size]
            vecs = embed_texts(batch)
            for txt, vec in zip(batch, vecs):
                cache[txt] = vec
    return [cache[t] for t in texts]


def _format_vector_literal(vec: np.ndarray) -> str:
    return "[" + ",".join(f"{float(x):.6f}" for x in vec) + "]"


def _flush_copy(
    conn: Any,
    cur: Any,
    ticket_batch: list[tuple[Any, ...]],
    chunk_batch: list[tuple[int, int, str, dict[str, Any]]],
    embed_cache: dict[str, np.ndarray],
) -> int:
    """Bulk-insert a batch into Neon using Postgres CSV COPY + staging tables."""
    cur.execute(
        """
        CREATE TEMP TABLE IF NOT EXISTS _stg_tickets (
            ticket_id bigint,
            external_id text,
            subject text,
            description text,
            product_area text,
            issue_type text,
            priority text,
            status text,
            assignee text,
            resolution_note text,
            source text,
            metadata jsonb,
            created_at timestamptz,
            updated_at timestamptz
        ) ON COMMIT DELETE ROWS
        """
    )
    cur.execute(
        """
        CREATE TEMP TABLE IF NOT EXISTS _stg_embeddings (
            ticket_id bigint,
            chunk_index int,
            embedded_text text,
            embedding vector(384),
            metadata jsonb
        ) ON COMMIT DELETE ROWS
        """
    )

    with cur.copy(
        "COPY _stg_tickets ("
        "ticket_id, external_id, subject, description, product_area, issue_type, "
        "priority, status, assignee, resolution_note, source, metadata, created_at, updated_at"
        ") FROM STDIN"
    ) as copy:
        for row in ticket_batch:
            (
                ticket_id, external_id, subject, description, product_area,
                issue_type, priority, status, assignee, resolution_note,
                source, meta_jsonb, created_at, updated_at,
            ) = row
            meta_str = json.dumps(meta_jsonb.obj) if isinstance(meta_jsonb, Jsonb) else json.dumps(meta_jsonb)
            copy.write_row((
                ticket_id, external_id, subject, description, product_area,
                issue_type, priority, status, assignee, resolution_note,
                source, meta_str, created_at, updated_at,
            ))

    cur.execute(
        """
        INSERT INTO tickets (
            ticket_id, external_id, subject, description, product_area,
            issue_type, priority, status, assignee, resolution_note,
            source, metadata, created_at, updated_at
        )
        SELECT
            ticket_id, external_id, subject, description, product_area,
            issue_type, priority, status, assignee, resolution_note,
            source, metadata, COALESCE(created_at, NOW()), COALESCE(updated_at, NOW())
        FROM _stg_tickets
        ON CONFLICT (ticket_id) DO NOTHING
        """
    )

    embedded_count = 0
    if chunk_batch:
        texts = [item[2] for item in chunk_batch]
        vectors = _embed_with_cache(texts, embed_cache)
        with cur.copy(
            "COPY _stg_embeddings (ticket_id, chunk_index, embedded_text, embedding, metadata) FROM STDIN"
        ) as copy:
            for (tid, cidx, ctxt, meta), vec in zip(chunk_batch, vectors):
                copy.write_row((tid, cidx, ctxt, _format_vector_literal(vec), json.dumps(meta)))

        cur.execute(
            """
            INSERT INTO ticket_embeddings (
                ticket_id, chunk_index, embedded_text, embedding, metadata, updated_at
            )
            SELECT ticket_id, chunk_index, embedded_text, embedding, metadata, NOW()
            FROM _stg_embeddings
            ON CONFLICT (ticket_id, chunk_index) DO UPDATE SET
                embedded_text = EXCLUDED.embedded_text,
                embedding = EXCLUDED.embedding,
                metadata = EXCLUDED.metadata,
                updated_at = NOW()
            """
        )
        embedded_count = len(chunk_batch)

    conn.commit()
    return embedded_count


def load_csv_to_neon(
    csv_path: Path,
    column_map: dict[str, str | None],
    start_row: int = 0,
    limit: int | None = 10_000,
    batch_size: int = 128,
    source: str = "kaggle",
    fast_copy: bool = False,
) -> dict[str, Any]:
    """Stream CSV rows in low-RAM batches, embed via FastEmbed, and upsert to Neon."""
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")
    if start_row < 0:
        raise ValueError("start_row must be >= 0")
    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive (or None for full load)")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    t0 = time.time()
    end_row = None if limit is None else start_row + limit
    processed = 0
    embedded_chunks = 0
    max_ticket_id = 0
    embed_cache: dict[str, np.ndarray] = {}

    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        columns = list(reader.fieldnames or [])
        validate_column_map(column_map, columns)

        mapped_cols = {v for v in column_map.values() if v is not None}
        extra_cols = [c for c in columns if c not in mapped_cols]

        with get_conn() as conn:
            with conn.cursor() as cur:
                ticket_batch: list[tuple[Any, ...]] = []
                chunk_batch: list[tuple[int, int, str, dict[str, Any]]] = []

                def _flush() -> None:
                    nonlocal embedded_chunks
                    if not ticket_batch:
                        return
                    if fast_copy:
                        embedded_chunks += _flush_copy(conn, cur, ticket_batch, chunk_batch, embed_cache)
                    else:
                        cur.executemany(
                            """
                            INSERT INTO tickets (
                                ticket_id, external_id, subject, description, product_area,
                                issue_type, priority, status, assignee, resolution_note,
                                source, metadata, created_at, updated_at
                            ) VALUES (
                                %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                                COALESCE(%s, NOW()), COALESCE(%s, NOW())
                            )
                            ON CONFLICT (ticket_id) DO NOTHING
                            """,
                            ticket_batch,
                        )
                        if chunk_batch:
                            texts = [item[2] for item in chunk_batch]
                            vectors = _embed_with_cache(texts, embed_cache)
                            emb_rows = [
                                (tid, cidx, ctxt, vec.tolist(), Jsonb(meta))
                                for (tid, cidx, ctxt, meta), vec in zip(chunk_batch, vectors)
                            ]
                            cur.executemany(
                                """
                                INSERT INTO ticket_embeddings (
                                    ticket_id, chunk_index, embedded_text, embedding, metadata, updated_at
                                )
                                VALUES (%s, %s, %s, %s, %s, NOW())
                                ON CONFLICT (ticket_id, chunk_index) DO UPDATE SET
                                    embedded_text = EXCLUDED.embedded_text,
                                    embedding = EXCLUDED.embedding,
                                    metadata = EXCLUDED.metadata,
                                    updated_at = NOW()
                                """,
                                emb_rows,
                            )
                            embedded_chunks += len(emb_rows)
                        conn.commit()
                    ticket_batch.clear()
                    chunk_batch.clear()

                for idx, row in enumerate(reader):
                    if idx < start_row:
                        continue
                    if end_row is not None and idx >= end_row:
                        break
                    ticket_tuple, chunk_specs = prepare_ticket_row(
                        row=row,
                        abs_idx=idx + 1,
                        column_map=column_map,
                        extra_cols=extra_cols,
                        source=source,
                    )
                    ticket_batch.append(ticket_tuple)
                    chunk_batch.extend(chunk_specs)
                    max_ticket_id = max(max_ticket_id, int(ticket_tuple[0]))
                    processed += 1

                    if len(ticket_batch) >= batch_size:
                        _flush()
                        elapsed = time.time() - t0
                        print(
                            f"  Committed {processed:,} rows ({embedded_chunks:,} vectors, "
                            f"{len(embed_cache):,} unique embedded, {elapsed:.1f}s)...",
                            flush=True,
                        )

                _flush()

                cur.execute(
                    "SELECT setval('ticket_id_seq', COALESCE((SELECT MAX(ticket_id) FROM tickets), 1), true)"
                )
                seq_row = cur.fetchone()
                synced_seq = int(next(iter(seq_row.values()))) if isinstance(seq_row, dict) else int(seq_row[0])
                conn.commit()

    return {
        "rows_processed": processed,
        "vectors_upserted": embedded_chunks,
        "unique_texts_embedded": len(embed_cache),
        "max_batch_ticket_id": max_ticket_id,
        "ticket_id_seq": synced_seq,
        "next_app_ticket_id": synced_seq + 1,
        "elapsed_seconds": round(time.time() - t0, 2),
    }


def _print_inspection(report: dict[str, Any]) -> None:
    print(f"\nShape: {report['total_rows']:,} rows x {len(report['columns'])} columns")
    print("\n=== COLUMN SUMMARY ===")
    for item in report["column_summary"]:
        print(
            f"  {item['column']:24s} | non_null={item['non_null']:>7,} | "
            f"missing={item['missing_pct']:>6.2f}% | unique={item['unique_values']:>7,}"
        )
    if report["repetition"]:
        print("\n=== RESOLUTION / REPLY REPETITION CHECK ===")
        for col, info in report["repetition"].items():
            print(
                f"\n  Column '{col}': empty={info['missing_pct']:.2f}% | "
                f"unique={info['unique_values']:,} | duplication={info['duplication_pct']:.2f}%"
            )
            for val, cnt in info["top_5"]:
                preview = val[:90] + ("..." if len(val) > 90 else "")
                print(f"    ({cnt:,}x) {preview}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Inspect, embed (FastEmbed ONNX), and load a ticket CSV into Neon PostgreSQL."
    )
    parser.add_argument("--csv", type=Path, required=True, help="Path to local ticket CSV file.")
    parser.add_argument(
        "--inspect-only",
        action="store_true",
        help="Inspect columns and repetition stats without writing to Neon.",
    )
    parser.add_argument(
        "--column-map",
        type=Path,
        default=None,
        help="Optional JSON file mapping TicketRaiser fields to custom CSV column names.",
    )
    parser.add_argument("--start", type=int, default=0, help="0-based starting CSV row (default: 0).")
    parser.add_argument(
        "--limit",
        type=int,
        default=10_000,
        help="Max rows to load safely (default: 10000). Ignored if --full is set.",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Load all rows from --start to EOF (check DB size first!).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="Rows per embedding + DB commit batch (default: 128).",
    )
    parser.add_argument(
        "--source",
        type=str,
        default="kaggle",
        help="Value stored in tickets.source (default: kaggle).",
    )
    parser.add_argument(
        "--fast-copy",
        action="store_true",
        help="Use Postgres COPY into staging tables (much faster for 10k-100k remote loads).",
    )
    args = parser.parse_args(argv)

    try:
        if args.inspect_only:
            report = inspect_csv_file(args.csv)
            _print_inspection(report)
            return 0

        col_map = load_column_map(args.column_map)
        limit = None if args.full else args.limit
        print(
            f"Loading {args.csv} -> Neon (start={args.start:,}, "
            f"limit={'ALL' if limit is None else f'{limit:,}'}, batch_size={args.batch_size})..."
        )
        result = load_csv_to_neon(
            csv_path=args.csv,
            column_map=col_map,
            start_row=args.start,
            limit=limit,
            batch_size=args.batch_size,
            source=args.source,
            fast_copy=args.fast_copy,
        )
        print(
            f"\nDone! Rows processed: {result['rows_processed']:,} | "
            f"Vectors upserted: {result['vectors_upserted']:,} | "
            f"Unique texts embedded: {result['unique_texts_embedded']:,} | "
            f"Elapsed: {result['elapsed_seconds']}s | "
            f"Next app ticket ID: T-{result['next_app_ticket_id']}"
        )
        db_report = get_db_size_report()
        total_bytes = int(db_report["summary"]["total_bytes"])
        total_mb = total_bytes / (1024 ** 2)
        print(
            f"Neon DB size: {db_report['summary']['total_pretty']} "
            f"({total_mb:.1f} MB / {NEON_FREE_LIMIT_MB:.0f} MB free limit)"
        )
        return 0
    except DatabaseConfigError as exc:
        print(f"\n[CONFIG NEEDED] {exc}")
        return 1
    except Exception as exc:
        print(f"\n[ERROR] {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
