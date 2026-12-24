from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"

SHEET1_PATH = RAW_DIR / "online_retail_II_sheet1.csv"
SHEET2_PATH = RAW_DIR / "online_retail_II_sheet2.csv"

DEFAULT_LOG_REG_PATH = BASE_DIR / "models" / "log_reg_pipeline.joblib"
DEFAULT_RANDOM_FOREST_PATH = BASE_DIR / "models" / "random_forest_pipeline.joblib"
DEFAULT_XGBOOST_PATH = BASE_DIR / "models" / "xgboost_pipeline.joblib"

MODELS_PATHS = {
    "log_reg": DEFAULT_LOG_REG_PATH,
    "random_forest": DEFAULT_RANDOM_FOREST_PATH,
    "xgboost": DEFAULT_XGBOOST_PATH,
}

FEATURE_COLS = [
    "recency_days",
    "frequency",
    "monetary",
    "avg_monetary",
    "tenure_days",
    "purchase_rate",
]
