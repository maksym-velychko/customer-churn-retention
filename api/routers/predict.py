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

    models = getattr(request.app.state, "models", None)

    if (
        not models
        or models.get("log_reg") is None
        or models.get("random_forest") is None
        or models.get("xgboost") is None
    ):
        # Guard requests before lifespan finishes or if loading failed.
        raise HTTPException(status_code=503, detail="Something is not loaded")

    if not payload.customers:
        return BatchPredictResponse(
            log_reg_customers=[],
            random_forest_customers=[],
            xgboost_customers=[],
        )

    df = pd.DataFrame([customer.model_dump() for customer in payload.customers])
    X = df.rename(columns={"customer_id": "Customer ID"})[FEATURE_COLS]

    predictions = {}

    for model_name in ("log_reg", "random_forest", "xgboost"):
        model = models[model_name]
        scored_df = df.copy()

        # Sort descending so the top slice is highest risk.
        scored_df["churn_proba"] = model.predict_proba(X)[:, 1]
        scored_df = scored_df.sort_values(
            by="churn_proba",
            ascending=False,
        ).reset_index(drop=True)

        # Always flag at least one customer for non-empty batches when top_fraction > 0.
        top_count = max(1, int(len(scored_df) * payload.top_fraction))
        scored_df["is_top_risk"] = False
        scored_df.loc[: top_count - 1, "is_top_risk"] = True

        customers = scored_df.to_dict(orient="records")

        predictions[f"{model_name}_customers"] = customers

    return BatchPredictResponse(
        log_reg_customers=predictions["log_reg_customers"],
        random_forest_customers=predictions["random_forest_customers"],
        xgboost_customers=predictions["xgboost_customers"],
    )
