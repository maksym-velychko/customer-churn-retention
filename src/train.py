import os
from pathlib import Path

import joblib
import mlflow
import pandas as pd
from dotenv import find_dotenv, load_dotenv
from sklearn.metrics import roc_auc_score

from src.config import (
    DEFAULT_LOG_REG_PATH,
    DEFAULT_RANDOM_FOREST_PATH,
    FEATURE_COLS,
)
from src.pipeline import build_pipelines
from src.preparing_data import build_features_and_target, load_and_clean_data

load_dotenv(find_dotenv())

MODEL_PATHS: dict[str, str | Path] = {
    "log_reg_pipeline": DEFAULT_LOG_REG_PATH,
    "random_forest_pipeline": DEFAULT_RANDOM_FOREST_PATH,
}


def evaluate_top_k(
    y_true: pd.Series,
    y_proba: pd.Series,
    k_fraction: float = 0.2,
) -> float:
    """Computes churn recall within the top k_fraction highest-risk customers.
    Args:
        y_true: True binary labels (1 for churn, 0 for active).
        y_proba: Predicted probabilities of churn.
        k_fraction: Fraction of top predicted churners to evaluate.
    Returns:
        Recall of the top k_fraction predicted churners.
    """

    # Determine the number of top predicted churners to evaluate
    n_top = max(1, int(len(y_true) * k_fraction))

    top_indices = y_proba.sort_values(ascending=False).index[:n_top]
    total_churners = y_true.sum()

    if total_churners == 0:
        return 0.0

    return float(y_true.loc[top_indices].sum() / total_churners)


def train_and_evaluate(
    pipelines: dict[str, object],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    k_fraction: float = 0.2,
<<<<<<< HEAD
) -> dict[str, Any]:
    """Fits the pipeline on a past cutoff and evaluates ranking and top-k recall.
    Args:
        df: The full transaction DataFrame.
        pipeline: A scikit-learn Pipeline object for training and prediction.
        train_cutoff: Cutoff date for the training set.
        test_cutoff: Cutoff date for the test set.
        feature_cols: List of feature column names to use for training.
        horizon_days: Number of days to look ahead for churn evaluation.
        k_fraction: Fraction of top predicted churners to evaluate recall on.
    Returns:
<<<<<<< HEAD
        Dict with ROC AUC score and recall of top k_fraction churners.
=======
        Dict with ROC-AUC score and recall of top k_fraction churners.
>>>>>>> 6706603 (feat(pipeline): add multi-model dict with RandomForest preprocessing)
    """
    train_df = build_features_and_target(df, train_cutoff, horizon_days)
    test_df = build_features_and_target(df, test_cutoff, horizon_days)
=======
) -> dict[str, dict[str, object]]:
    results: dict[str, dict[str, object]] = {}
>>>>>>> baca466 (feat(train): add multi-model training and MLflow logging)

    for name, model in pipelines.items():
        model.fit(X_train, y_train)
        proba = pd.Series(model.predict_proba(X_test)[:, 1], index=X_test.index)

        results[name] = {
            "model": model,
            "roc_auc": float(roc_auc_score(y_test, proba)),
            "recall_top_k": evaluate_top_k(y_test, proba, k_fraction=k_fraction),
        }

    return results


def main() -> None:
    horizon_days = 60
    k_fraction = 0.2
    train_cutoff = pd.Timestamp("2011-03-01")
    test_cutoff = pd.Timestamp("2011-09-01")

    df_clean = load_and_clean_data()
    train_df = build_features_and_target(df_clean, train_cutoff, horizon_days)
    test_df = build_features_and_target(df_clean, test_cutoff, horizon_days)

    X_train, y_train = train_df[FEATURE_COLS], train_df["y"]
    X_test, y_test = test_df[FEATURE_COLS], test_df["y"]

    pipelines = build_pipelines()
    results = train_and_evaluate(
        pipelines=pipelines,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        k_fraction=k_fraction,
    )

    print(f"Train shape: {X_train.shape}, churn rate: {y_train.mean():.3f}")
    print(f"Test shape:  {X_test.shape}, churn rate: {y_test.mean():.3f}")

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
    experiment_name = os.getenv("MLFLOW_EXPERIMENT_NAME")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    for name, res in results.items():
        raw_path = MODEL_PATHS.get(name, Path("artifacts") / f"{name}.joblib")
        model_path = Path(raw_path)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(res["model"], model_path)

        roc_auc = float(res["roc_auc"])
        recall_top_k = float(res["recall_top_k"])

        print(
            f"\n[{name}] ROC-AUC: {roc_auc:.4f}, "
            f"Recall@Top{int(k_fraction * 100)}%: {recall_top_k:.4f}"
        )

        with mlflow.start_run(run_name=f"{name}_rfm"):
            mlflow.log_params(
                {
                    "model_name": name,
                    "train_cutoff": str(train_cutoff.date()),
                    "test_cutoff": str(test_cutoff.date()),
                    "horizon_days": horizon_days,
                    "k_fraction": k_fraction,
                    "n_features": len(FEATURE_COLS),
                    "train_rows": X_train.shape[0],
                    "test_rows": X_test.shape[0],
                }
            )
            mlflow.log_metrics(
                {
                    "roc_auc": roc_auc,
                    "recall_top_20pct": recall_top_k,
                    "y_train_mean": float(y_train.mean()),
                    "y_test_mean": float(y_test.mean()),
                }
            )
            mlflow.log_dict({"feature_cols": FEATURE_COLS}, "feature_columns.json")
            mlflow.log_artifact(str(model_path), artifact_path="model")


if __name__ == "__main__":
    main()
