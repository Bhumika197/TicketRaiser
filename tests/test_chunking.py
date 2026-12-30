"""Unit tests for text chunking, ticket embedding format, and FastEmbed vectors."""

import numpy as np
import pytest

from app.embeddings import (
    build_ticket_embedding_text,
    chunk_text,
    chunk_ticket_text,
    embed_text,
)


def test_short_ticket_stays_single_vector() -> None:
    text = "Cannot sign in after changing my password this morning."
    chunks = chunk_ticket_text(text)
    assert len(chunks) == 1
    assert chunks[0] == text


def test_long_ticket_splits_with_overlap() -> None:
    words = [f"word{i}" for i in range(400)]
    chunks = chunk_ticket_text(" ".join(words), max_words=180, overlap_words=30)
    assert len(chunks) == 3
    # Verify overlap between chunk 0 tail and chunk 1 head
    assert chunks[0].split()[-10:] == chunks[1].split()[20:30]


def test_chunk_text_edge_cases() -> None:
    assert chunk_text("") == []
    assert chunk_text("   ") == []
    with pytest.raises(ValueError):
        chunk_text("hello world", max_words=0)
    with pytest.raises(ValueError):
        chunk_text("hello world", max_words=10, overlap_words=10)


def test_build_ticket_embedding_text_includes_resolution_when_present() -> None:
    formatted = build_ticket_embedding_text(
        subject="MFA failure",
        description="Invalid 6-digit code",
        product_area="login_auth",
        priority="High",
        status="Resolved",
        resolution_note="Synced mobile device clock and reset MFA.",
    )
    assert "Subject: MFA failure" in formatted
    assert "Product Area: login_auth" in formatted
    assert "Status: Resolved" in formatted
    assert "Resolution: Synced mobile device clock and reset MFA." in formatted


def test_fastembed_produces_normalized_384d_vector() -> None:
    vec = embed_text("Unable to log in with SSO")
    assert vec.shape == (384,)
    assert vec.dtype == np.float32
    assert abs(float(np.linalg.norm(vec)) - 1.0) < 1e-3
