"""Runtime loader for the trained TF-IDF + Logistic Regression model bundle.

Provides an instant, zero-API, zero-PyTorch alternative to FastEmbed vector search
so users can switch live between:
  - Pre-trained neural embeddings (all-MiniLM-L6-v2 + pgvector HNSW)
  - Trained classical ML (TF-IDF + Logistic Regression trained on 100k Kaggle tickets)
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
BUNDLE_PATH = MODEL_DIR / "ticket_ml_bundle.joblib"
METRICS_PATH = MODEL_DIR / "model_metrics.json"


def is_ml_model_available(bundle_path: Path = BUNDLE_PATH) -> bool:
    """Return True if the trained joblib model artifact exists on disk."""
    return bundle_path.exists()


@lru_cache(maxsize=1)
def _load_bundle(path_str: str) -> dict[str, Any]:
    import joblib

    return joblib.load(path_str)


def get_ml_model_metrics() -> dict[str, Any] | None:
    """Return training/evaluation metrics JSON if present."""
    if METRICS_PATH.exists():
        try:
            return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        except Exception:
            return None
    if is_ml_model_available():
        bundle = _load_bundle(str(BUNDLE_PATH))
        return bundle.get("metrics")
    return None


def predict_issue_type(text: str, top_k: int = 3) -> dict[str, Any]:
    """Predict ticket issue_type and confidence probabilities using the trained model."""
    cleaned = " ".join((text or "").split()).strip()
    if not cleaned:
        raise ValueError("Please enter ticket text to classify.")
    if not is_ml_model_available():
        raise FileNotFoundError(
            "Trained ML model not found. Run: python scripts/train_model.py"
        )

    bundle = _load_bundle(str(BUNDLE_PATH))
    clf = bundle["classifier"]
    probs = np.asarray(clf.predict_proba([cleaned])[0], dtype=np.float64)
    classes = list(clf.classes_)
    order = np.argsort(probs)[::-1][: max(1, top_k)]
    top_preds = [
        {"label": str(classes[i]), "confidence": round(float(probs[i]), 4)}
        for i in order
    ]
    return {
        "label": top_preds[0]["label"],
        "confidence": top_preds[0]["confidence"],
        "top_predictions": top_preds,
        "model_name": bundle.get("metrics", {}).get("model_name", "TF-IDF + Logistic Regression"),
    }


def search_tickets_tfidf(
    query: str,
    limit: int = 5,
    min_similarity: float = 0.12,
) -> list[dict[str, Any]]:
    """Retrieve matching resolved 100k Kaggle patterns using the trained TF-IDF index."""
    cleaned = " ".join((query or "").split()).strip()
    if not cleaned:
        return []
    if not is_ml_model_available():
        return []

    bundle = _load_bundle(str(BUNDLE_PATH))
    vec = bundle["retrieval_vectorizer"]
    matrix = bundle["retrieval_matrix"]
    patterns: list[dict[str, Any]] = bundle["patterns"]

    q_vec = vec.transform([cleaned])
    sims = cosine_similarity(q_vec, matrix).ravel()
    order = np.argsort(sims)[::-1]

    results: list[dict[str, Any]] = []
    for idx in order:
        score = float(sims[idx])
        if score < min_similarity:
            break
        p = patterns[int(idx)]
        results.append(
            {
                "ticket_id": p["ticket_id"],
                "external_id": p["external_id"],
                "subject": p["subject"],
                "description": p["subject"],
                "product_area": p["product_area"],
                "issue_type": p["issue_type"],
                "priority": p["priority"],
                "status": "Resolved",
                "resolution_note": p["resolution_note"],
                "support_count": p["support_count"],
                "similarity": round(score, 4),
            }
        )
        if len(results) >= limit:
            break
    return results
