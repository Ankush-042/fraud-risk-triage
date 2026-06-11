from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "creditcard.csv"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

TARGET_COLUMN = "Class"
BASE_FEATURES = ["Time", "Amount"]
PCA_FEATURES = [f"V{i}" for i in range(1, 29)]
FEATURE_COLUMNS = BASE_FEATURES + PCA_FEATURES

RANDOM_STATE = 42
TEST_SIZE = 0.2

DEFAULT_COST_FALSE_NEGATIVE = 500.0
DEFAULT_COST_FALSE_POSITIVE = 25.0
DEFAULT_REVIEW_CAPACITY_RATE = 0.08


def ensure_directories() -> None:
    for path in (DATA_DIR, RAW_DATA_PATH.parent, PROCESSED_DIR, MODELS_DIR, REPORTS_DIR):
        path.mkdir(parents=True, exist_ok=True)
