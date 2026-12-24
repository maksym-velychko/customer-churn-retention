from pathlib import Path

from fastapi.testclient import TestClient

from api.main import app
from src.config import DEFAULT_LOG_REG_PATH, DEFAULT_RANDOM_FOREST_PATH

client = TestClient(app=app)


def test_health_endpoint():
    response = client.get("/health/")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "log_reg_path": Path(DEFAULT_LOG_REG_PATH).exists(),
        "random_forest": Path(DEFAULT_RANDOM_FOREST_PATH).exists(),
    }


def test_predict_features_missing_model_returns_503(valid_payload):
    with TestClient(app) as client:
        client.app.state.models = None

        response = client.post(url="predict/features/", json=valid_payload)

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

        log_reg_customers = data["log_reg_customers"]
        log_reg_probabilities = [row["churn_proba"] for row in log_reg_customers]
        log_reg_flags = [row["is_top_risk"] for row in log_reg_customers]
        assert log_reg_probabilities == sorted(log_reg_probabilities, reverse=True)
        assert log_reg_flags == [True, False, False]

        random_forest_customers = data["random_forest_customers"]
        random_forest_probabilities = [
            row["churn_proba"] for row in random_forest_customers
        ]
        random_forest_flags = [row["is_top_risk"] for row in random_forest_customers]
        assert random_forest_probabilities == sorted(
            random_forest_probabilities, reverse=True
        )
        assert random_forest_flags == [True, False, False]
