import pandas as pd
from fastapi import APIRouter, HTTPException, Request

from api.schemas import BatchPredictRequest, BatchPredictResponse
from src.predict import FEATURE_COLS

predict_router = APIRouter(prefix="/predict", tags=["predict"])


@predict_router.post("/features", response_model=BatchPredictResponse)
def predict_features(
    payload: BatchPredictRequest, request: Request
) -> BatchPredictResponse:
    """Score a batch of customers from precomputed RFM features and flag top risk."""

    model = getattr(request.app.state, "model", None)
    if model is None:
        # Guard against requests arriving before startup lifespan finishes or if loading failed.
        raise HTTPException(status_code=503, detail="Model is not loaded")

    if not payload.customers:
        return BatchPredictResponse(customers=[])

    # Align schema field names with the feature columns expected by the sklearn pipeline.
    df = pd.DataFrame([customer.model_dump() for customer in payload.customers])
    X = df.rename(columns={"customer_id": "Customer ID"})[FEATURE_COLS]

    # Rank descending first so slicing the top fraction marks the highest-risk cohort.
    df["churn_proba"] = model.predict_proba(X)[:, 1]
    df = df.sort_values(by="churn_proba", ascending=False).reset_index(drop=True)

    # Always flag at least one customer for non-empty batches when top_fraction > 0.
    top_count = max(1, int(len(df) * payload.top_fraction))
    df["is_top_risk"] = False
    df.loc[: top_count - 1, "is_top_risk"] = True

    customers = df.to_dict(orient="records")
    return BatchPredictResponse(customers=customers)
