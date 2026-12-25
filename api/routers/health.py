from pathlib import Path

from fastapi import APIRouter

from src.config import MODELS_PATHS

health_router = APIRouter(prefix="/health", tags=["health"])


@health_router.get("/")
def health() -> dict[str, object]:
    """Return service liveness status and the configured model artifact path."""
    return {
        "status": "ok",
        "log_reg_path": Path(MODELS_PATHS["log_reg"]).exists(),
        "random_forest": Path(MODELS_PATHS["random_forest"]).exists(),
        "xgboost": Path(MODELS_PATHS["xgboost"]).exists(),
    }
