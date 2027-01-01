"""Unit tests for the trained TF-IDF + Logistic Regression model bundle."""

from __future__ import annotations

from pathlib import Path

import pytest

from app import ml_model


def test_trained_bundle_exists_and_metrics_are_honest() -> None:
    assert ml_model.is_ml_model_available() is True
    metrics = ml_model.get_ml_model_metrics()
    assert metrics is not None
    assert metrics["training_rows"] == 100_000
    assert metrics["num_classes"] == 8
    assert 0.0 <= metrics["stratified_80_20_accuracy"] <= 1.0
    assert 0.0 <= metrics["unseen_message_group_accuracy"] <= 1.0


def test_predict_issue_type_returns_probabilities() -> None:
    res = ml_model.predict_issue_type("I cannot log in; the system says my password is incorrect.", top_k=3)
    assert res["label"] == "account_access"
    assert res["confidence"] > 0.5
    assert len(res["top_predictions"]) == 3


def test_predict_issue_type_rejects_empty_text() -> None:
    with pytest.raises(ValueError):
        ml_model.predict_issue_type("   ")


def test_tfidf_search_returns_resolved_patterns() -> None:
    hits = ml_model.search_tickets_tfidf("suspicious login on my account", limit=3)
    assert len(hits) >= 1
    assert hits[0]["status"] == "Resolved"
    assert hits[0]["support_count"] > 0
    assert hits[0]["resolution_note"]


def test_missing_bundle_returns_false_and_empty_search(tmp_path: Path) -> None:
    assert ml_model.is_ml_model_available(tmp_path / "missing.joblib") is False
    assert ml_model.search_tickets_tfidf("") == []
