import os
from pathlib import Path
from typing import Any

import joblib
import mlflow
import numpy as np
import pandas as pd
from dotenv import find_dotenv, load_dotenv
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from src.config import DEFAULT_LOG_REG_PATH
from src.pipeline import build_pipeline
from src.preparing_data import build_features_and_target, load_and_clean_data

load_dotenv(find_dotenv())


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
    df: pd.DataFrame,
    pipeline: Pipeline,
    train_cutoff: pd.Timestamp,
    test_cutoff: pd.Timestamp,
    feature_cols: list[str],
    horizon_days: int = 60,
    k_fraction: float = 0.2,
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

    X_train, y_train = train_df[feature_cols], train_df["y"]
    X_test, y_test = test_df[feature_cols], test_df["y"]

    pipeline.fit(X_train, y_train)
    # Column 1 is P(y = 1), i.e., probability of churn within horizon_days.
    test_proba = pd.Series(pipeline.predict_proba(X_test)[:, 1], index=X_test.index)

    # Extract feature names and coefficients from the trained model
    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]

    feature_names = preprocessor.get_feature_names_out()
    coefs = model.coef_[0]

    # Sort by absolute weight so strongest drivers (positive or negative) appear first.
    coefs_dataframe = pd.DataFrame(
        {
            "features": feature_names,
            "coef": coefs,
            "abs_coef": np.abs(coefs),
        }
    ).sort_values("abs_coef", ascending=False)

    return {
        "X_train_shape": X_train.shape,
        "X_test_shape": X_test.shape,
        "y_train_mean": y_train.mean(),
        "y_test_mean": y_test.mean(),
        "roc_auc": float(roc_auc_score(y_test, test_proba)),
        f"recall_top_{int(k_fraction * 100)}pct": evaluate_top_k(y_test, test_proba),
        "coefs_dataframe": coefs_dataframe,
        "intercept": model.intercept_[0],
        "k_fraction": k_fraction,
    }


def main() -> None:
    horizon_days = 60
    train_cutoff = pd.Timestamp("2011-03-01")
    test_cutoff = pd.Timestamp("2011-09-01")
    feature_cols = [
        "recency_days",
        "frequency",
        "monetary",
        "avg_monetary",
        "tenure_days",
        "purchase_rate",
    ]

    df_clean = load_and_clean_data()
    pipeline = build_pipeline()

    training_result = train_and_evaluate(
        df=df_clean,
        pipeline=pipeline,
        train_cutoff=train_cutoff,
        test_cutoff=test_cutoff,
        feature_cols=feature_cols,
        horizon_days=horizon_days,
    )

    model_path = Path(DEFAULT_LOG_REG_PATH)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)

    print(
        f"Train shape: {training_result['X_train_shape']}, "
        f"churn rate: {training_result['y_train_mean']:.3f}"
    )
    print(
        f"Test shape:  {training_result['X_test_shape']}, "
        f"churn rate: {training_result['y_test_mean']:.3f}"
    )
    print(f"ROC-AUC:          {training_result['roc_auc']:.4f}")
    print(f"Recall@Top20%:    {training_result['recall_top_20pct']:.4f}")
    print(f"\nIntercept: {training_result['intercept']:.4f}")
    print(training_result["coefs_dataframe"])

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI") or "file:./mlruns"
    experiment_name = os.getenv("MLFLOW_EXPERIMENT_NAME") or "Churn retention system"
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name="logreg_rfm_baseline"):
        mlflow.log_params(
            {
                "train_cutoff": str(train_cutoff.date()),
                "test_cutoff": str(test_cutoff.date()),
                "horizon_days": horizon_days,
                "k_fraction": training_result["k_fraction"],
                "n_features": len(feature_cols),
                "train_rows": training_result["X_train_shape"][0],
                "test_rows": training_result["X_test_shape"][0],
            }
        )

        mlflow.log_metrics(
            {
                "roc_auc": training_result["roc_auc"],
                "recall_top_20pct": training_result["recall_top_20pct"],
                "intercept": training_result["intercept"],
                "y_train_mean": float(training_result["y_train_mean"]),
                "y_test_mean": float(training_result["y_test_mean"]),
            }
        )

        mlflow.log_dict({"feature_cols": feature_cols}, "feature_columns.json")
        mlflow.log_dict(
            {
                "coefficients": training_result["coefs_dataframe"].to_dict(
                    orient="records"
                )
            },
            "coefficients.json",
        )

        mlflow.log_artifact(str(model_path), artifact_path="model")


if __name__ == "__main__":
    main()
