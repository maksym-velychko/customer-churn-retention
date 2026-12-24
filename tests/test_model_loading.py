import pickle
from pathlib import Path

import joblib
import pytest

EXPECTED_MODEL_KEYS = {"log_reg", "random_forest", "xgboost"}


def test_load_missing_file(tmp_path: Path):
    missing = tmp_path / "does_not_exist.joblib"

    with pytest.raises(FileNotFoundError):
        joblib.load(missing)


def test_load_corrupted_file(tmp_path: Path):
    broken = tmp_path / "broken.joblib"
    broken.write_bytes(b"not a valid joblib payload")

    with pytest.raises(
        (EOFError, ValueError, KeyError, OSError, pickle.UnpicklingError)
    ):
        joblib.load(broken)


def test_load_wrong_object_type(tmp_path: Path):
    wrong = tmp_path / "not_a_model.joblib"
    joblib.dump({"not": "a model"}, wrong)

    loaded = joblib.load(wrong)
    assert not hasattr(loaded, "predict_proba")


def test_load_valid_artifacts(tmp_path: Path, dummy_models):
    artifact_path = tmp_path / "pipeline.joblib"
    joblib.dump(dummy_models, artifact_path)

    loaded = joblib.load(artifact_path)

    assert isinstance(loaded, dict)
    assert set(loaded.keys()) == EXPECTED_MODEL_KEYS
    for model_name in EXPECTED_MODEL_KEYS:
        assert hasattr(loaded[model_name], "predict_proba")
