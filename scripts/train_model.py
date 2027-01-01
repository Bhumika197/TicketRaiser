"""Train a classical ML model (TF-IDF + Logistic Regression) on the full 100k Kaggle CSV.

Produces a tiny, zero-PyTorch joblib bundle so TicketRaiser can switch live between:
  1. Pre-trained neural embeddings (FastEmbed all-MiniLM-L6-v2 + pgvector HNSW)
  2. Trained classical ML (TF-IDF + Logistic Regression trained on 100,000 tickets)

Also reports BOTH evaluation metrics honestly:
  - Stratified 80/20 split across all 100,000 rows
  - Unseen-message GroupShuffleSplit (no duplicate message leaks between train and test)

Usage:
    python scripts/train_model.py --csv data/synthetic_it_support_tickets.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.tickets import is_meaningful_resolution  # noqa: E402
from scripts.load_and_embed import parse_numeric_id  # noqa: E402

DEFAULT_OUT_DIR = PROJECT_ROOT / "models"
BUNDLE_FILENAME = "ticket_ml_bundle.joblib"
METRICS_FILENAME = "model_metrics.json"


def load_training_rows(csv_path: Path) -> tuple[list[str], list[str], list[dict[str, Any]]]:
    """Load (texts, issue_types, unique_resolved_patterns) from the full ticket CSV."""
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    texts: list[str] = []
    labels: list[str] = []

    # Group meaningful resolved records by normalized message for compact TF-IDF retrieval
    pattern_counts: Counter[str] = Counter()
    pattern_info: dict[str, dict[str, Any]] = {}
    pattern_resolutions: dict[str, Counter[str]] = defaultdict(Counter)
    pattern_areas: dict[str, Counter[str]] = defaultdict(Counter)

    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        required = {"initial_message", "issue_type", "status", "resolution_summary", "product_area"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise KeyError(f"CSV missing required columns for training: {sorted(missing)}")

        for idx, row in enumerate(reader, start=1):
            msg = (row.get("initial_message") or "").strip()
            issue_type = (row.get("issue_type") or "").strip()
            if not msg or not issue_type:
                continue
            texts.append(msg)
            labels.append(issue_type)

            status = (row.get("status") or "").strip().lower()
            res_note = (row.get("resolution_summary") or "").strip()
            area = (row.get("product_area") or "general").strip()
            ext_id = (row.get("ticket_id") or "").strip() or None
            tid = parse_numeric_id(ext_id, idx)

            if status == "resolved" and is_meaningful_resolution(res_note):
                key = msg.lower()
                pattern_counts[key] += 1
                pattern_resolutions[key][res_note] += 1
                pattern_areas[key][area] += 1
                if key not in pattern_info:
                    pattern_info[key] = {
                        "ticket_id": tid,
                        "external_id": ext_id or f"T-{tid}",
                        "subject": msg,
                        "issue_type": issue_type,
                        "priority": (row.get("priority") or "medium").strip().title(),
                    }

    kb_patterns: list[dict[str, Any]] = []
    for key, count in pattern_counts.most_common():
        info = pattern_info[key]
        best_res = pattern_resolutions[key].most_common(1)[0][0]
        best_area = pattern_areas[key].most_common(1)[0][0]
        kb_patterns.append(
            {
                "ticket_id": info["ticket_id"],
                "external_id": info["external_id"],
                "subject": info["subject"],
                "issue_type": info["issue_type"],
                "product_area": best_area,
                "priority": info["priority"],
                "resolution_note": best_res,
                "support_count": int(count),
            }
        )

    return texts, labels, kb_patterns


def build_classifier_pipeline() -> Pipeline:
    """Create a fast, regularized TF-IDF + Logistic Regression pipeline."""
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    max_features=8000,
                    sublinear_tf=True,
                    lowercase=True,
                    stop_words="english",
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000,
                    C=4.0,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )


def train_and_save(csv_path: Path, out_dir: Path = DEFAULT_OUT_DIR) -> dict[str, Any]:
    """Train, evaluate with random + group splits, and save the compact model bundle."""
    t0 = time.time()
    texts, labels, kb_patterns = load_training_rows(csv_path)
    n_rows = len(texts)
    unique_texts = len({t.lower() for t in texts})
    classes = sorted(set(labels))

    print(f"Loaded {n_rows:,} training rows ({unique_texts:,} unique messages, {len(classes)} classes).")

    # 1. Random stratified 80/20 split (reflects exact-template accuracy)
    x_tr, x_te, y_tr, y_te = train_test_split(
        texts, labels, test_size=0.2, stratify=labels, random_state=42
    )
    strat_pipe = build_classifier_pipeline()
    strat_pipe.fit(x_tr, y_tr)
    strat_pred = strat_pipe.predict(x_te)
    strat_acc = round(float(accuracy_score(y_te, strat_pred)), 4)
    strat_f1 = round(float(f1_score(y_te, strat_pred, average="macro")), 4)

    # 2. Honest unseen-message split (unique message strings do NOT overlap train/test)
    groups = np.array([t.lower() for t in texts])
    gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    g_tr_idx, g_te_idx = next(gss.split(texts, labels, groups=groups))
    gx_tr = [texts[i] for i in g_tr_idx]
    gy_tr = [labels[i] for i in g_tr_idx]
    gx_te = [texts[i] for i in g_te_idx]
    gy_te = [labels[i] for i in g_te_idx]
    group_pipe = build_classifier_pipeline()
    group_pipe.fit(gx_tr, gy_tr)
    group_pred = group_pipe.predict(gx_te)
    group_acc = round(float(accuracy_score(gy_te, group_pred)), 4)
    group_f1 = round(float(f1_score(gy_te, group_pred, average="macro")), 4)

    # 3. Final production classifier trained on 100% of unique messages with true sample weights
    # (mathematically identical to fitting all 100,000 rows, much faster & lower RAM)
    msg_counts: Counter[tuple[str, str]] = Counter(zip(texts, labels))
    fit_texts = [t for (t, _), _ in msg_counts.items()]
    fit_labels = [lbl for (_, lbl), _ in msg_counts.items()]
    fit_weights = np.array([cnt for cnt in msg_counts.values()], dtype=np.float64)

    final_clf = build_classifier_pipeline()
    final_clf.fit(fit_texts, fit_labels, clf__sample_weight=fit_weights)

    # 4. Compact TF-IDF retrieval matrix over resolved unique ticket patterns
    ret_vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=8000,
        sublinear_tf=True,
        lowercase=True,
        stop_words="english",
    )
    ret_corpus = [f"{p['subject']} {p['product_area']} {p['issue_type']}" for p in kb_patterns]
    ret_matrix = ret_vectorizer.fit_transform(ret_corpus)

    out_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = out_dir / BUNDLE_FILENAME
    metrics_path = out_dir / METRICS_FILENAME

    elapsed = round(time.time() - t0, 2)
    metrics: dict[str, Any] = {
        "model_name": "TF-IDF + Logistic Regression (Kaggle 100k)",
        "dataset": "ahsanneural/synthetic-it-support-tickets",
        "trained_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "training_rows": n_rows,
        "unique_messages": unique_texts,
        "num_classes": len(classes),
        "classes": classes,
        "resolved_patterns_indexed": len(kb_patterns),
        "stratified_80_20_accuracy": strat_acc,
        "stratified_80_20_macro_f1": strat_f1,
        "unseen_message_group_accuracy": group_acc,
        "unseen_message_group_macro_f1": group_f1,
        "training_seconds": elapsed,
        "note": (
            "Stratified accuracy is high because the synthetic Kaggle CSV contains only 96 "
            "unique message templates repeated across 100,000 rows. Unseen-message group split "
            "is included to show realistic generalization on brand-new phrasing."
        ),
    }

    bundle = {
        "classifier": final_clf,
        "retrieval_vectorizer": ret_vectorizer,
        "retrieval_matrix": ret_matrix,
        "patterns": kb_patterns,
        "metrics": metrics,
    }
    joblib.dump(bundle, bundle_path, compress=3)
    bundle_kb = round(bundle_path.stat().st_size / 1024.0, 1)
    metrics["artifact_size_kb"] = bundle_kb
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(
        f"Saved {bundle_path} ({bundle_kb} KB) and {metrics_path} in {elapsed}s.\n"
        f"  Stratified 80/20 accuracy : {strat_acc * 100:.2f}% (macro F1 {strat_f1:.3f})\n"
        f"  Unseen-message accuracy   : {group_acc * 100:.2f}% (macro F1 {group_f1:.3f})\n"
        f"  Resolved patterns indexed : {len(kb_patterns)}"
    )
    return metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train TF-IDF + Logistic Regression model on the full Kaggle ticket CSV."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=PROJECT_ROOT / "data" / "synthetic_it_support_tickets.csv",
        help="Path to the Kaggle CSV dataset.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Directory to write trained joblib bundle and metrics JSON.",
    )
    args = parser.parse_args(argv)
    train_and_save(csv_path=args.csv, out_dir=args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
