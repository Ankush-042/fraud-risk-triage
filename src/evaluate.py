from __future__ import annotations

import json

import joblib
import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve, roc_auc_score, roc_curve

from .config import MODELS_DIR, REPORTS_DIR, ensure_directories
from .triage import evaluate_threshold


def evaluate_saved_model(threshold: float | None = None) -> dict:
    ensure_directories()
    model = joblib.load(MODELS_DIR / "best_model.joblib")
    x_test = joblib.load(MODELS_DIR / "x_test_scaled.joblib")
    y_test = joblib.load(MODELS_DIR / "y_test.joblib")
    probabilities = model.predict_proba(x_test)[:, 1]

    if threshold is None:
        metrics_path = MODELS_DIR / "metrics.json"
        if metrics_path.exists():
            threshold = json.loads(metrics_path.read_text(encoding="utf-8"))["threshold"]["threshold"]
        else:
            threshold = 0.5

    predictions = (probabilities >= threshold).astype(int)
    precision, recall, pr_thresholds = precision_recall_curve(y_test, probabilities)
    fpr, tpr, roc_thresholds = roc_curve(y_test, probabilities)
    report = {
        "threshold": float(threshold),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "pr_auc": float(average_precision_score(y_test, probabilities)),
        "confusion_matrix": confusion_matrix(y_test, predictions, labels=[0, 1]).tolist(),
        "threshold_metrics": evaluate_threshold(np.asarray(y_test), probabilities, threshold, 500, 25).to_dict(),
        "pr_curve": {
            "precision": precision.tolist(),
            "recall": recall.tolist(),
            "thresholds": pr_thresholds.tolist(),
        },
        "roc_curve": {
            "fpr": fpr.tolist(),
            "tpr": tpr.tolist(),
            "thresholds": roc_thresholds.tolist(),
        },
    }
    with (REPORTS_DIR / "evaluation_report.json").open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
    return report


if __name__ == "__main__":
    print(json.dumps(evaluate_saved_model(), indent=2))
