"""Database helper layer using psycopg v3 and parameterized SQL only."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row

from app.config import load_settings


class DatabaseConfigError(RuntimeError):
    """Raised when DATABASE_URL is missing or still uses the example placeholder."""


def _require_database_url() -> str:
    cfg = load_settings()
    if not cfg.has_valid_database_url():
        raise DatabaseConfigError(
            "DATABASE_URL is not configured. Copy .env.example to .env and paste "
            "your Neon PostgreSQL connection string (with ?sslmode=require)."
        )
    return cfg.database_url


@contextmanager
def get_conn(register_pgvector: bool = True) -> Iterator[psycopg.Connection]:
    """Open a Neon PostgreSQL connection and commit/rollback cleanly."""
    dsn = _require_database_url()
    conn = psycopg.connect(dsn, row_factory=dict_row, connect_timeout=15)
    try:
        if register_pgvector:
            try:
                register_vector(conn)
            except psycopg.ProgrammingError:
                # Vector extension may not exist yet (e.g. before schema.sql runs).
                pass
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def execute_sql_file(sql_path: Path) -> None:
    """Execute a trusted local SQL schema file inside a transaction."""
    sql_text = sql_path.read_text(encoding="utf-8")
    # Disable register_pgvector here because schema.sql creates the extension first.
    with get_conn(register_pgvector=False) as conn:
        with conn.cursor() as cur:
            cur.execute(sql_text)


def fetch_one(query: str, params: Sequence[Any] | None = None) -> dict[str, Any] | None:
    """Run a parameterized SELECT and return one row as a dict (or None)."""
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(query, params or ())
            return cur.fetchone()


def fetch_all(query: str, params: Sequence[Any] | None = None) -> list[dict[str, Any]]:
    """Run a parameterized SELECT and return all rows as dicts."""
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(query, params or ())
            return list(cur.fetchall())


def execute(query: str, params: Sequence[Any] | None = None) -> int:
    """Run a parameterized INSERT/UPDATE/DELETE and return affected row count."""
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(query, params or ())
            return cur.rowcount


def get_db_size_report() -> dict[str, Any]:
    """Return total database size and per-table (data + index) storage breakdown."""
    with get_conn(register_pgvector=False) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    current_database() AS database_name,
                    pg_database_size(current_database()) AS total_bytes,
                    pg_size_pretty(pg_database_size(current_database())) AS total_pretty
                """
            )
            summary = cur.fetchone()

            cur.execute(
                """
                SELECT
                    relname AS table_name,
                    pg_size_pretty(pg_relation_size(relid)) AS data_size,
                    pg_size_pretty(pg_indexes_size(relid)) AS index_size,
                    pg_size_pretty(pg_total_relation_size(relid)) AS total_size,
                    pg_total_relation_size(relid) AS total_bytes
                FROM pg_catalog.pg_statio_user_tables
                ORDER BY pg_total_relation_size(relid) DESC
                """
            )
            tables = list(cur.fetchall())

    return {"summary": summary, "tables": tables}
