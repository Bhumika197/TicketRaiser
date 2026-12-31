"""Database helper layer using psycopg v3 connection pooling and parameterized SQL only."""

from __future__ import annotations

import atexit
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from app.config import load_settings


class DatabaseConfigError(RuntimeError):
    """Raised when DATABASE_URL is missing or still uses the example placeholder."""


_POOL_LOCK = threading.Lock()
_POOL: ConnectionPool | None = None
_POOL_DSN: str | None = None


def _require_database_url() -> str:
    cfg = load_settings()
    if not cfg.has_valid_database_url():
        raise DatabaseConfigError(
            "DATABASE_URL is not configured. Add it to .env.local (local) "
            "or App Settings -> Secrets (Streamlit Community Cloud)."
        )
    return cfg.database_url


def _configure_conn(conn: psycopg.Connection) -> None:
    """Register pgvector once per physical connection inside the pool."""
    try:
        register_vector(conn)
    except psycopg.ProgrammingError:
        # Vector extension may not exist yet (e.g. before schema.sql runs).
        pass


def _get_pool(dsn: str) -> ConnectionPool:
    """Return a shared, thread-safe Neon connection pool (reuses TLS handshakes)."""
    global _POOL, _POOL_DSN
    with _POOL_LOCK:
        if _POOL is not None and _POOL_DSN == dsn and not _POOL.closed:
            return _POOL
        if _POOL is not None and not _POOL.closed:
            try:
                _POOL.close()
            except Exception:
                pass
        _POOL = ConnectionPool(
            conninfo=dsn,
            min_size=1,
            max_size=10,
            timeout=15.0,
            max_waiting=40,
            max_idle=300.0,
            check=ConnectionPool.check_connection,
            configure=_configure_conn,
            kwargs={"row_factory": dict_row, "connect_timeout": 15},
            open=True,
        )
        _POOL_DSN = dsn
        return _POOL


def close_pool() -> None:
    """Close the shared connection pool cleanly on process exit."""
    global _POOL, _POOL_DSN
    with _POOL_LOCK:
        if _POOL is not None and not _POOL.closed:
            try:
                _POOL.close()
            except Exception:
                pass
        _POOL = None
        _POOL_DSN = None


atexit.register(close_pool)


@contextmanager
def get_conn(register_pgvector: bool = True) -> Iterator[psycopg.Connection]:
    """Borrow a pooled Neon PostgreSQL connection and commit/rollback cleanly."""
    dsn = _require_database_url()
    if not register_pgvector:
        # Direct connection used only for schema bootstrap before pgvector exists.
        conn = psycopg.connect(dsn, row_factory=dict_row, connect_timeout=15)
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()
        return

    pool = _get_pool(dsn)
    with pool.connection() as conn:
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise


def execute_sql_file(sql_path: Path) -> None:
    """Execute a trusted local SQL schema file inside a transaction."""
    sql_text = sql_path.read_text(encoding="utf-8")
    with get_conn(register_pgvector=False) as conn:
        with conn.cursor() as cur:
            cur.execute(sql_text)


def fetch_one(query: str, params: Sequence[Any] | None = None) -> dict[str, Any] | None:
    """Run a parameterized SELECT on a pooled connection and return one row."""
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(query, params or ())
            return cur.fetchone()


def fetch_all(query: str, params: Sequence[Any] | None = None) -> list[dict[str, Any]]:
    """Run a parameterized SELECT on a pooled connection and return all rows."""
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
    with get_conn() as conn:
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
