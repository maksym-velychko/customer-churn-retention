from pydantic import BaseModel, Field


class CustomerFeatures(BaseModel):
    """Input RFM features for a single customer used during inference."""

    customer_id: int
    recency_days: float = Field(ge=0)
    frequency: float = Field(ge=0)
    monetary: float = Field(ge=0)
    avg_monetary: float = Field(ge=0)
    tenure_days: float = Field(ge=0)
    purchase_rate: float = Field(ge=0)


class BatchPredictRequest(BaseModel):
    '''Request payload for batch churn scoring and top-risk segmentation."'''

    customers: list[CustomerFeatures] = Field(min_length=1)
    top_fraction: float = Field(default=0.2, gt=0, le=1)


class ScoredCustomer(CustomerFeatures):
    """Customer record enriched with predicted churn probability and risk flag."""

    churn_proba: float
    is_top_risk: bool


class BatchPredictResponse(BaseModel):
    """Response container for scored customers ordered by descending risk."""

    log_reg_customers: list[ScoredCustomer]
    random_forest_customers: list[ScoredCustomer]
    xgboost_customers: list[ScoredCustomer]
