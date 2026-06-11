from __future__ import annotations

import json
from dataclasses import asdict

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

try:
    from imblearn.over_sampling import SMOTE
except ImportError:  # pragma: no cover
    SMOTE = None

try:
    from xgboost import XGBClassifier
except ImportError:  # pragma: no cover
    XGBClassifier = None

from .config import (
    DEFAULT_COST_FALSE_NEGATIVE,
    DEFAULT_COST_FALSE_POSITIVE,
    DEFAULT_REVIEW_CAPACITY_RATE,
    FEATURE_COLUMNS,
    MODELS_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
    ensure_directories,
)
from .data import load_creditcard_data
from .explain import model_feature_importance
from .preprocess import fit_scale_train_test, split_features
from .triage import optimize_threshold


def build_models(class_weight_ratio: float):
    models = {
        "logistic_regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=None,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=220,
            max_depth=12,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }
    if XGBClassifier is not None:
        models["xgboost"] = XGBClassifier(
            n_estimators=320,
            max_depth=4,
            learning_rate=0.045,
            subsample=0.9,
            colsample_bytree=0.85,
            objective="binary:logistic",
            eval_metric="aucpr",
            scale_pos_weight=class_weight_ratio,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    return models


def score_model(name: str, model, x_test, y_test) -> dict:
    probabilities = model.predict_proba(x_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    return {
        "model": name,
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "pr_auc": float(average_precision_score(y_test, probabilities)),
        "precision_at_0_50": float(precision_score(y_test, predictions, zero_division=0)),
        "recall_at_0_50": float(recall_score(y_test, predictions, zero_division=0)),
        "f1_at_0_50": float(f1_score(y_test, predictions, zero_division=0)),
    }


def train(allow_demo: bool = False) -> dict:
    ensure_directories()
    df, profile = load_creditcard_data(allow_demo=allow_demo)
    x_train, x_test, y_train, y_test = split_features(df)
    x_train_scaled, x_test_scaled, scaler = fit_scale_train_test(x_train, x_test)

    negative = int((y_train == 0).sum())
    positive = int((y_train == 1).sum())
    class_weight_ratio = negative / max(positive, 1)

    x_fit = x_train_scaled
    y_fit = y_train
    if SMOTE is not None and positive >= 6:
        smote = SMOTE(random_state=RANDOM_STATE, k_neighbors=min(5, positive - 1))
        x_fit, y_fit = smote.fit_resample(x_train_scaled, y_train)

    results = []
    trained_models = {}
    for name, model in build_models(class_weight_ratio).items():
        model.fit(x_fit, y_fit)
        trained_models[name] = model
        results.append(score_model(name, model, x_test_scaled, y_test))

    best_result = max(results, key=lambda item: item["pr_auc"])
    best_model = trained_models[best_result["model"]]
    y_proba = best_model.predict_proba(x_test_scaled)[:, 1]
    threshold = optimize_threshold(
        np.asarray(y_test),
        y_proba,
        cost_false_negative=DEFAULT_COST_FALSE_NEGATIVE,
        cost_false_positive=DEFAULT_COST_FALSE_POSITIVE,
        max_review_rate=DEFAULT_REVIEW_CAPACITY_RATE,
        min_recall=0.75,
    )

    importance = model_feature_importance(best_model, FEATURE_COLUMNS)
    payload = {
        "dataset": asdict(profile),
        "results": results,
        "best_model": best_result["model"],
        "best_result": best_result,
        "threshold": threshold.to_dict(),
        "feature_importance": importance.head(15).to_dict(orient="records"),
    }

    joblib.dump(best_model, MODELS_DIR / "best_model.joblib")
    joblib.dump(scaler, MODELS_DIR / "scaler.joblib")
    joblib.dump(x_test, MODELS_DIR / "x_test_raw.joblib")
    joblib.dump(x_test_scaled, MODELS_DIR / "x_test_scaled.joblib")
    joblib.dump(y_test, MODELS_DIR / "y_test.joblib")
    with (MODELS_DIR / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)
    with (REPORTS_DIR / "training_summary.json").open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)
    return payload


if __name__ == "__main__":
    summary = train(allow_demo=False)
    print(json.dumps(summary["best_result"], indent=2))
