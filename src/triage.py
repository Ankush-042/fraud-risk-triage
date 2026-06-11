from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_curve


@dataclass(frozen=True)
class ThresholdResult:
    threshold: float
    precision: float
    recall: float
    f1: float
    true_positives: int
    false_positives: int
    true_negatives: int
    false_negatives: int
    expected_cost: float
    review_rate: float

    def to_dict(self) -> dict:
        return asdict(self)


def classify_risk(probability: float, review_threshold: float, block_threshold: float) -> str:
    if probability >= block_threshold:
        return "Block"
    if probability >= review_threshold:
        return "Review"
    return "Approve"


def add_triage_columns(
    transactions: pd.DataFrame,
    probabilities: np.ndarray,
    review_threshold: float,
    block_threshold: float,
) -> pd.DataFrame:
    enriched = transactions.copy()
    enriched["fraud_probability"] = probabilities
    enriched["risk_action"] = [
        classify_risk(float(prob), review_threshold, block_threshold) for prob in probabilities
    ]
    enriched["risk_band"] = pd.cut(
        enriched["fraud_probability"],
        bins=[-0.001, review_threshold, block_threshold, 1.001],
        labels=["Low", "Medium", "High"],
    ).astype(str)
    enriched["expected_loss"] = enriched["fraud_probability"] * enriched.get("Amount", 0)
    return enriched.sort_values(["fraud_probability", "expected_loss"], ascending=False)


def evaluate_threshold(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    threshold: float,
    cost_false_negative: float,
    cost_false_positive: float,
) -> ThresholdResult:
    y_pred = (y_proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    expected_cost = (fn * cost_false_negative) + (fp * cost_false_positive)
    review_rate = float((tp + fp) / len(y_true)) if len(y_true) else 0.0
    return ThresholdResult(
        threshold=float(threshold),
        precision=float(precision),
        recall=float(recall),
        f1=float(f1),
        true_positives=int(tp),
        false_positives=int(fp),
        true_negatives=int(tn),
        false_negatives=int(fn),
        expected_cost=float(expected_cost),
        review_rate=review_rate,
    )


def optimize_threshold(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    cost_false_negative: float,
    cost_false_positive: float,
    max_review_rate: float,
    min_recall: float,
) -> ThresholdResult:
    thresholds = np.unique(np.round(np.linspace(0.01, 0.99, 199), 4))
    candidates = [
        evaluate_threshold(y_true, y_proba, thr, cost_false_negative, cost_false_positive)
        for thr in thresholds
    ]
    feasible = [
        result
        for result in candidates
        if result.review_rate <= max_review_rate and result.recall >= min_recall
    ]
    if not feasible:
        feasible = [result for result in candidates if result.review_rate <= max_review_rate] or candidates
    return min(feasible, key=lambda item: (item.expected_cost, -item.f1))


def precision_recall_table(y_true: np.ndarray, y_proba: np.ndarray) -> pd.DataFrame:
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
    rows = []
    for idx, threshold in enumerate(thresholds):
        rows.append(
            {
                "threshold": float(threshold),
                "precision": float(precision[idx]),
                "recall": float(recall[idx]),
            }
        )
    return pd.DataFrame(rows)
