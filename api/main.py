from contextlib import asynccontextmanager

import joblib
from fastapi import FastAPI

from api.routers.health import health_router
from api.routers.predict import predict_router
from src.config import DEFAULT_LOG_REG_PATH, DEFAULT_RANDOM_FOREST_PATH


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the serialized churn pipeline once at startup and release on shutdown."""

    # Store on app.state so routers share one in-memory pipeline across requests.
    app.state.models = {
        "log_reg": joblib.load(DEFAULT_LOG_REG_PATH),
        "random_forest": joblib.load(DEFAULT_RANDOM_FOREST_PATH),
    }
    yield


app = FastAPI(title="Customer churn retention APP", lifespan=lifespan)
app.include_router(health_router)
app.include_router(predict_router)
