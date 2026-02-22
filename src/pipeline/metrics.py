"""Evaluation metrics for anomaly ranking outputs."""

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def precision_recall_at_k(y_true, scores, k: int) -> tuple[float, float]:
    """Compute Precision@K and Recall@K using top anomaly scores."""

    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores).astype(float)
    k = int(max(1, min(k, len(y))))

    topk_idx = np.argsort(-s)[:k]
    tp_at_k = int(y[topk_idx].sum())

    precision_k = tp_at_k / k
    recall_k = tp_at_k / max(int(y.sum()), 1)
    return precision_k, recall_k


def evaluate_scores(y_true, scores) -> dict:
    """Return consolidated metrics used in notebook and production reports."""

    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores).astype(float)

    k1 = max(1, int(0.01 * len(y)))
    k5 = max(1, int(0.05 * len(y)))
    p1, r1 = precision_recall_at_k(y, s, k1)
    p5, r5 = precision_recall_at_k(y, s, k5)

    return {
        "val_auc": float(roc_auc_score(y, s)),
        "val_pr_auc": float(average_precision_score(y, s)),
        "k_1pct": int(k1),
        "k_5pct": int(k5),
        "precision_at_1pct": float(p1),
        "recall_at_1pct": float(r1),
        "precision_at_5pct": float(p5),
        "recall_at_5pct": float(r5),
    }
