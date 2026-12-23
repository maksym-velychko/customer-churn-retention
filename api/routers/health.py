from fastapi import APIRouter

from src.config import DEFAULT_LOG_REG_PATH

health_router = APIRouter(prefix="/health", tags=["health"])


@health_router.get("/")
def health() -> dict[str, str]:
    """Return service liveness status and the configured model artifact path."""
    return {"status": "ok", "model_path": str(DEFAULT_LOG_REG_PATH)}
