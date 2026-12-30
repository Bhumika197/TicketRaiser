"""Application configuration loaded securely from env vars, .env/.env.local, or Streamlit Secrets.

Resolution order (highest priority first):
1. OS environment variables
2. Local .env and .env.local files (ignored by Git)
3. Streamlit Community Cloud secrets (st.secrets), if running inside Streamlit

Never hardcodes real credentials or prints secret values.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = PROJECT_ROOT / ".env"
ENV_LOCAL_PATH = PROJECT_ROOT / ".env.local"

# Load .env and .env.local (never overrides already-set OS environment variables).
# Note: `neon init` writes Neon credentials into .env.local automatically.
load_dotenv(dotenv_path=ENV_PATH, override=False)
load_dotenv(dotenv_path=ENV_LOCAL_PATH, override=False)


def _get_raw(name: str, default: str = "") -> str:
    """Read a config value from OS env first, falling back to Streamlit Cloud secrets."""
    val = os.getenv(name)
    if val is not None and val.strip() != "":
        return val.strip()

    try:
        import streamlit as st

        if name in st.secrets:
            secret_val = st.secrets[name]
            if secret_val is not None:
                text = str(secret_val).strip()
                if text != "":
                    return text
    except Exception:
        # Safe outside Streamlit runtime or when no secrets.toml exists locally.
        pass

    return default


def _get_int(name: str, default: int) -> int:
    raw = _get_raw(name, "")
    if not raw:
        return default
    return int(raw)


def _get_float(name: str, default: float) -> float:
    raw = _get_raw(name, "")
    if not raw:
        return default
    return float(raw)


@dataclass(frozen=True)
class Settings:
    database_url: str
    llm_provider: str
    llm_fallback_provider: str
    gemini_api_key: str
    gemini_model: str
    groq_api_key: str
    groq_model: str
    llm_timeout_seconds: int
    embedding_model: str
    embedding_dim: int
    embedding_max_tokens: int
    rag_similarity_threshold: float
    rag_top_k_tickets: int
    rag_top_k_docs: int
    radar_window_minutes: int
    radar_min_tickets: int
    radar_similarity_threshold: float
    default_assignee: str

    def has_valid_database_url(self) -> bool:
        return bool(
            self.database_url
            and self.database_url.startswith(("postgresql://", "postgres://"))
            and "USER:PASSWORD@HOST" not in self.database_url
        )


def load_settings() -> Settings:
    """Read current environment / secret values into an immutable Settings object."""
    return Settings(
        database_url=_get_raw("DATABASE_URL", ""),
        llm_provider=_get_raw("LLM_PROVIDER", "gemini").lower(),
        llm_fallback_provider=_get_raw("LLM_FALLBACK_PROVIDER", "groq").lower(),
        gemini_api_key=_get_raw("GEMINI_API_KEY", ""),
        gemini_model=_get_raw("GEMINI_MODEL", "gemini-3.1-flash-lite"),
        groq_api_key=_get_raw("GROQ_API_KEY", ""),
        groq_model=_get_raw("GROQ_MODEL", "llama-3.1-8b-instant"),
        llm_timeout_seconds=_get_int("LLM_TIMEOUT_SECONDS", 30),
        embedding_model=_get_raw(
            "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        ),
        embedding_dim=_get_int("EMBEDDING_DIM", 384),
        embedding_max_tokens=_get_int("EMBEDDING_MAX_TOKENS", 256),
        rag_similarity_threshold=_get_float("RAG_SIMILARITY_THRESHOLD", 0.45),
        rag_top_k_tickets=_get_int("RAG_TOP_K_TICKETS", 5),
        rag_top_k_docs=_get_int("RAG_TOP_K_DOCS", 3),
        radar_window_minutes=_get_int("RADAR_WINDOW_MINUTES", 60),
        radar_min_tickets=_get_int("RADAR_MIN_TICKETS", 3),
        radar_similarity_threshold=_get_float("RADAR_SIMILARITY_THRESHOLD", 0.72),
        default_assignee=_get_raw("DEFAULT_ASSIGNEE", "Unassigned"),
    )


settings = load_settings()
