from pathlib import Path

from fastapi.testclient import TestClient

from api.main import app
from src.config import MODELS_PATHS

MODEL_RESPONSE_KEYS = (
    "log_reg_customers",
    "random_forest_customers",
    "xgboost_customers",
)


def test_health_endpoint():
    with TestClient(app) as client:
        response = client.get("/health/")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "log_reg_path": Path(MODELS_PATHS["log_reg"]).exists(),
        "random_forest": Path(MODELS_PATHS["random_forest"]).exists(),
        "xgboost": Path(MODELS_PATHS["xgboost"]).exists(),
    }


def test_predict_features_missing_model_returns_503(valid_payload):
    with TestClient(app) as client:
        client.app.state.models = None

        response = client.post(url="/predict/features/", json=valid_payload)

        assert response.status_code == 503


def test_predict_with_valid_features(valid_payload, dummy_models):
    with TestClient(app) as client:
        client.app.state.models = dummy_models
        response = client.post(url="/predict/features", json=valid_payload)

        assert response.status_code == 200


def test_predict_with_invalid_features(invalid_payload):
    with TestClient(app) as client:
        response = client.post(url="/predict/features", json=invalid_payload)

        assert response.status_code == 422


def test_predict_features_sorting_and_top_risk(valid_payload, dummy_models):
    with TestClient(app) as client:
        client.app.state.models = dummy_models
        response = client.post(url="/predict/features", json=valid_payload)

    assert response.status_code == 200
    data = response.json()
    expected_count = len(valid_payload["customers"])

    for key in MODEL_RESPONSE_KEYS:
        rows = data[key]
        probabilities = [row["churn_proba"] for row in rows]
        flags = [row["is_top_risk"] for row in rows]

        assert len(rows) == expected_count
        assert probabilities == sorted(probabilities, reverse=True)
        assert flags == [True, False, False]
