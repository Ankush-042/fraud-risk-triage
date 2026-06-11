from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

from .config import FEATURE_COLUMNS, PCA_FEATURES, RAW_DATA_PATH, TARGET_COLUMN


@dataclass(frozen=True)
class DatasetProfile:
    rows: int
    columns: int
    fraud_count: int
    legitimate_count: int
    fraud_rate: float
    source: str


def validate_creditcard_schema(df: pd.DataFrame) -> None:
    missing = [col for col in FEATURE_COLUMNS + [TARGET_COLUMN] if col not in df.columns]
    if missing:
        raise ValueError(
            "Dataset is missing required columns: "
            + ", ".join(missing)
            + ". Expected Kaggle creditcard.csv schema."
        )


def load_creditcard_data(path: Path = RAW_DATA_PATH, allow_demo: bool = False) -> tuple[pd.DataFrame, DatasetProfile]:
    if path.exists():
        df = pd.read_csv(path)
        source = "Kaggle creditcard.csv"
    elif allow_demo:
        df = make_demo_dataset()
        source = "Synthetic demo data"
    else:
        raise FileNotFoundError(
            f"Dataset not found at {path}. Download Kaggle creditcard.csv and place it there."
        )

    validate_creditcard_schema(df)
    df = df[FEATURE_COLUMNS + [TARGET_COLUMN]].copy()
    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(int)
    profile = profile_dataset(df, source)
    return df, profile


def profile_dataset(df: pd.DataFrame, source: str) -> DatasetProfile:
    fraud_count = int(df[TARGET_COLUMN].sum())
    rows = int(len(df))
    legitimate_count = rows - fraud_count
    fraud_rate = fraud_count / rows if rows else 0.0
    return DatasetProfile(
        rows=rows,
        columns=int(df.shape[1]),
        fraud_count=fraud_count,
        legitimate_count=legitimate_count,
        fraud_rate=fraud_rate,
        source=source,
    )


def make_demo_dataset(rows: int = 8000, fraud_rate: float = 0.015, random_state: int = 42) -> pd.DataFrame:
    """Create a local demo dataset with the same schema as Kaggle creditcard.csv."""
    weights = [1.0 - fraud_rate, fraud_rate]
    x, y = make_classification(
        n_samples=rows,
        n_features=len(PCA_FEATURES),
        n_informative=12,
        n_redundant=6,
        n_clusters_per_class=2,
        weights=weights,
        class_sep=1.8,
        flip_y=0.002,
        random_state=random_state,
    )
    rng = np.random.default_rng(random_state)
    df = pd.DataFrame(x, columns=PCA_FEATURES)
    df.insert(0, "Amount", np.round(rng.lognormal(mean=3.35, sigma=1.05, size=rows), 2))
    df.insert(0, "Time", rng.integers(0, 172800, size=rows))
    fraud_mask = y == 1
    df.loc[fraud_mask, "Amount"] = np.round(df.loc[fraud_mask, "Amount"] * rng.uniform(1.2, 3.0), 2)
    df[TARGET_COLUMN] = y.astype(int)
    return df
