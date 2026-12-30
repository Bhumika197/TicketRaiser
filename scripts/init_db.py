"""Apply db/schema.sql to Neon PostgreSQL and verify tables, sequence, and pgvector."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.db import (  # noqa: E402
    DatabaseConfigError,
    execute_sql_file,
    fetch_all,
    fetch_one,
    get_db_size_report,
)

EXPECTED_TABLES = {
    "tickets",
    "ticket_history",
    "ticket_embeddings",
    "kb_documents",
    "kb_chunks",
    "incidents",
    "incident_tickets",
}


def main() -> int:
    schema_path = PROJECT_ROOT / "db" / "schema.sql"
    if not schema_path.exists():
        print(f"[ERROR] Schema file not found: {schema_path}")
        return 1

    print(f"Applying schema: {schema_path}")
    try:
        execute_sql_file(schema_path)
    except DatabaseConfigError as exc:
        print(f"\n[CONFIG NEEDED] {exc}")
        return 1
    except Exception as exc:
        print(f"\n[ERROR] Failed to apply schema: {exc}")
        return 1

    ext = fetch_one(
        "SELECT extname, extversion FROM pg_extension WHERE extname = %s",
        ("vector",),
    )
    if not ext:
        print("[ERROR] pgvector extension is NOT enabled!")
        return 1
    print(f"[OK] pgvector enabled (version {ext['extversion']})")

    rows = fetch_all(
        """
        SELECT table_name
        FROM information_schema.tables
        WHERE table_schema = %s
        ORDER BY table_name
        """,
        ("public",),
    )
    found_tables = {r["table_name"] for r in rows}
    missing = EXPECTED_TABLES - found_tables
    print(f"[OK] Tables found: {sorted(found_tables)}")
    if missing:
        print(f"[ERROR] Missing tables: {sorted(missing)}")
        return 1

    seq = fetch_one(
        """
        SELECT sequence_name, start_value, increment
        FROM information_schema.sequences
        WHERE sequence_schema = %s AND sequence_name = %s
        """,
        ("public", "ticket_id_seq"),
    )
    if not seq:
        print("[ERROR] ticket_id_seq sequence missing!")
        return 1
    print(
        f"[OK] Sequence '{seq['sequence_name']}' ready "
        f"(start={seq['start_value']}, step={seq['increment']})"
    )

    report = get_db_size_report()
    summary = report["summary"]
    print(
        f"\nDatabase '{summary['database_name']}' total size: "
        f"{summary['total_pretty']} ({summary['total_bytes']:,} bytes)"
    )
    print("\nPhase 1 schema initialization succeeded!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
