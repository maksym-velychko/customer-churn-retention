import numpy as np
import pytest


@pytest.fixture
def valid_payload() -> dict:
    return {
        "customers": [
            {
                "customer_id": 101,
                "recency_days": 140.0,
                "frequency": 1.0,
                "monetary": 45.0,
                "avg_monetary": 45.0,
                "tenure_days": 160.0,
                "purchase_rate": 0.006,
            },
            {
                "customer_id": 102,
                "recency_days": 95.0,
                "frequency": 2.0,
                "monetary": 110.0,
                "avg_monetary": 55.0,
                "tenure_days": 120.0,
                "purchase_rate": 0.017,
            },
            {
                "customer_id": 103,
                "recency_days": 45.0,
                "frequency": 5.0,
                "monetary": 420.0,
                "avg_monetary": 84.0,
                "tenure_days": 210.0,
                "purchase_rate": 0.024,
            },
        ],
        "top_fraction": 0.4,
    }


@pytest.fixture
def invalid_payload() -> dict:
    return {
        "customers": [
            {
                "customer_id": 101,
                "recency_days": -140.0,
                "frequency": 1.0,
                "monetary": 45.0,
                "avg_monetary": 45.0,
                "tenure_days": 160.0,
                "purchase_rate": 0.006,
            },
            {
                "customer_id": 102,
                "recency_days": 95.0,
                "frequency": 2.0,
                "monetary": 110.0,
                "avg_monetary": 55.0,
                "tenure_days": 120.0,
                "purchase_rate": 0.017,
            },
            {
                "customer_id": 103,
                "recency_days": 45.0,
                "frequency": 5.0,
                "monetary": 420.0,
                "avg_monetary": 84.0,
                "tenure_days": 210.0,
                "purchase_rate": 0.024,
            },
        ],
        "top_fraction": 0.4,
    }


class DummyModel:
    def predict_proba(self, X):

        scores = (
            (X["recency_days"] / (X["recency_days"].max() + 1.0))
            .clip(0.05, 0.95)
            .to_numpy()
        )
        return np.column_stack([1.0 - scores, scores])


@pytest.fixture
def dummy_models() -> dict[str, DummyModel]:
    return {
        "log_reg": DummyModel(),
        "random_forest": DummyModel(),
        "xgboost": DummyModel(),
    }
