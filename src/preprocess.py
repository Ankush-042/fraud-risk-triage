from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from .config import BASE_FEATURES, FEATURE_COLUMNS, RANDOM_STATE, TARGET_COLUMN, TEST_SIZE


def split_features(df: pd.DataFrame):
    x = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].astype(int).copy()
    return train_test_split(
        x,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )


def fit_scale_train_test(x_train: pd.DataFrame, x_test: pd.DataFrame):
    scaler = StandardScaler()
    x_train_scaled = x_train.copy()
    x_test_scaled = x_test.copy()
    x_train_scaled[BASE_FEATURES] = scaler.fit_transform(x_train[BASE_FEATURES])
    x_test_scaled[BASE_FEATURES] = scaler.transform(x_test[BASE_FEATURES])
    return x_train_scaled, x_test_scaled, scaler


def transform_features(x: pd.DataFrame, scaler: StandardScaler) -> pd.DataFrame:
    transformed = x[FEATURE_COLUMNS].copy()
    transformed[BASE_FEATURES] = scaler.transform(transformed[BASE_FEATURES])
    return transformed
