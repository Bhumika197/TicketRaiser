"""Lightweight embedding wrapper (FastEmbed ONNX — no PyTorch) and text chunker.

Uses the exact same model and text formatting across the live app and bulk CSV loader:
    sentence-transformers/all-MiniLM-L6-v2 (384 dims, max 256 tokens)
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Iterable

import numpy as np

from app.config import load_settings

# Conservative word budget so each chunk stays safely under 256 tokens
# (English prose averages ~1.3 tokens/word; 180 words ~= 234 tokens).
DEFAULT_MAX_WORDS = 180
DEFAULT_DOC_OVERLAP_WORDS = 35
DEFAULT_TICKET_OVERLAP_WORDS = 30


def chunk_text(
    text: str,
    max_words: int = DEFAULT_MAX_WORDS,
    overlap_words: int = DEFAULT_DOC_OVERLAP_WORDS,
) -> list[str]:
    """Split text into overlapping word chunks that fit within model token limits.

    Raises ValueError for invalid window/overlap combinations.
    """
    cleaned = " ".join((text or "").split())
    if not cleaned:
        return []
    if max_words <= 0:
        raise ValueError("max_words must be positive")
    if overlap_words < 0 or overlap_words >= max_words:
        raise ValueError("overlap_words must be >= 0 and < max_words")

    words = cleaned.split(" ")
    if len(words) <= max_words:
        return [cleaned]

    chunks: list[str] = []
    step = max_words - overlap_words
    start = 0
    while start < len(words):
        end = min(start + max_words, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start += step
    return chunks


def chunk_ticket_text(
    text: str,
    max_words: int = DEFAULT_MAX_WORDS,
    overlap_words: int = DEFAULT_TICKET_OVERLAP_WORDS,
) -> list[str]:
    """Keep a ticket as 1 vector unless it exceeds the model token limit."""
    return chunk_text(text, max_words=max_words, overlap_words=overlap_words)


def build_ticket_embedding_text(
    subject: str,
    description: str,
    product_area: str,
    priority: str | None = None,
    status: str | None = None,
    resolution_note: str | None = None,
) -> str:
    """Format ticket fields consistently for bulk CSV loading and live app upserts."""
    parts = [
        f"Subject: {(subject or '').strip()}",
        f"Product Area: {(product_area or '').strip()}",
    ]
    if priority:
        parts.append(f"Priority: {priority.strip()}")
    if status:
        parts.append(f"Status: {status.strip()}")
    parts.append(f"Description: {(description or '').strip()}")
    if resolution_note and resolution_note.strip():
        parts.append(f"Resolution: {resolution_note.strip()}")
    return "\n".join(parts)


@lru_cache(maxsize=1)
def _get_model(model_name: str):
    """Lazily initialize the FastEmbed ONNX model once per process."""
    # Keep logs clean on Windows and Streamlit Cloud
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    from fastembed import TextEmbedding

    return TextEmbedding(model_name=model_name)


def embed_texts(texts: Iterable[str]) -> list[np.ndarray]:
    """Embed a batch of strings into L2-normalized 384-dim float32 vectors."""
    items = list(texts)
    if not items:
        return []
    cfg = load_settings()
    model = _get_model(cfg.embedding_model)
    vectors = [np.asarray(vec, dtype=np.float32) for vec in model.embed(items)]
    for vec in vectors:
        if vec.shape[0] != cfg.embedding_dim:
            raise ValueError(
                f"Expected {cfg.embedding_dim}-dim embedding, got {vec.shape[0]}"
            )
    return vectors


def embed_text(text: str) -> np.ndarray:
    """Embed a single string into a 384-dim float32 numpy vector."""
    return embed_texts([text])[0]
