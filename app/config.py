"""Application configuration loaded strictly from environment variables / .env."""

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


def _get_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return int(raw)


def _get_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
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
    """Read current environment values into an immutable Settings object."""
    return Settings(
        database_url=os.getenv("DATABASE_URL", "").strip(),
        llm_provider=os.getenv("LLM_PROVIDER", "gemini").strip().lower(),
        llm_fallback_provider=os.getenv("LLM_FALLBACK_PROVIDER", "groq").strip().lower(),
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite").strip(),
        groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
        groq_model=os.getenv("GROQ_MODEL", "llama-3.1-8b-instant").strip(),
        embedding_model=os.getenv(
            "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        ).strip(),
        embedding_dim=_get_int("EMBEDDING_DIM", 384),
        embedding_max_tokens=_get_int("EMBEDDING_MAX_TOKENS", 256),
        rag_similarity_threshold=_get_float("RAG_SIMILARITY_THRESHOLD", 0.45),
        rag_top_k_tickets=_get_int("RAG_TOP_K_TICKETS", 5),
        rag_top_k_docs=_get_int("RAG_TOP_K_DOCS", 3),
        radar_window_minutes=_get_int("RADAR_WINDOW_MINUTES", 60),
        radar_min_tickets=_get_int("RADAR_MIN_TICKETS", 3),
        radar_similarity_threshold=_get_float("RADAR_SIMILARITY_THRESHOLD", 0.72),
        default_assignee=os.getenv("DEFAULT_ASSIGNEE", "Unassigned").strip(),
    )


settings = load_settings()
