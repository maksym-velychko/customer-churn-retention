from pathlib import Path

from fastapi import APIRouter

from src.config import DEFAULT_LOG_REG_PATH, DEFAULT_RANDOM_FOREST_PATH

health_router = APIRouter(prefix="/health", tags=["health"])


@health_router.get("/")
def health() -> dict[str, object]:
    """Return service liveness status and the configured model artifact path."""
    return {
        "status": "ok",
        "log_reg_path": Path(DEFAULT_LOG_REG_PATH).exists(),
        "random_forest": Path(DEFAULT_RANDOM_FOREST_PATH).exists(),
    }
