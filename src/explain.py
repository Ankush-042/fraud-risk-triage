from __future__ import annotations

import numpy as np
import pandas as pd


def model_feature_importance(model, feature_names: list[str]) -> pd.DataFrame:
    if hasattr(model, "feature_importances_"):
        values = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        values = np.abs(np.asarray(model.coef_).ravel())
    else:
        values = np.zeros(len(feature_names), dtype=float)

    total = values.sum()
    normalized = values / total if total else values
    return (
        pd.DataFrame({"feature": feature_names, "importance": normalized})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def local_reason_codes(model, row: pd.Series, global_importance: pd.DataFrame, top_n: int = 4) -> pd.DataFrame:
    top_features = global_importance.head(top_n)["feature"].tolist()
    values = []
    for feature in top_features:
        raw_value = float(row[feature])
        importance = float(global_importance.loc[global_importance["feature"] == feature, "importance"].iloc[0])
        values.append(
            {
                "feature": feature,
                "value": raw_value,
                "impact": importance * abs(raw_value),
                "direction": "raises risk" if raw_value >= 0 else "lowers risk",
            }
        )
    return pd.DataFrame(values).sort_values("impact", ascending=False)


def plain_english_explanation(probability: float, reasons: pd.DataFrame) -> str:
    if reasons.empty:
        return "The model assigned this risk score from the transaction pattern, but no dominant feature stood out."
    features = ", ".join(reasons.head(3)["feature"].tolist())
    level = "high" if probability >= 0.7 else "moderate" if probability >= 0.35 else "low"
    return (
        f"This transaction has {level} predicted fraud risk ({probability:.1%}). "
        f"The strongest risk signals are {features}, based on how this transaction differs from the learned legitimate pattern."
    )
