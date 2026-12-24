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
        client.app.state.model = None

        response = client.post(url="predict/features/", json=valid_payload)

        assert response.status_code == 503


def test_predict_with_valid_features(valid_payload, dummy_model, monkeypatch):
    monkeypatch.setattr(app.state, "model", dummy_model)
    response = client.post(url="predict/features/", json=valid_payload)

    assert response.status_code == 200


def test_predict_with_invalid_features(invalid_payload):
    response = client.post(url="predict/features/", json=invalid_payload)

    assert response.status_code == 422


def test_predict_features_sorting_and_top_risk(valid_payload, dummy_model):
    with TestClient(app) as client:
        client.app.state.model = dummy_model
        response = client.post(url="predict/features", json=valid_payload)

    assert response.status_code == 200
    customers = response.json()["customers"]

    probabilities = []
    for row in customers:
        probabilities.append(row["churn_proba"])

    assert probabilities == sorted(probabilities, reverse=True)

    flags = []
    for row in customers:
        flags.append(row["is_top_risk"])

    assert flags == [True, False, False]
