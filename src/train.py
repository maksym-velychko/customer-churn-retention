import os
from pathlib import Path

import joblib
import mlflow
import pandas as pd
from dotenv import find_dotenv, load_dotenv
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from src.config import FEATURE_COLS, MODELS_PATHS
from src.pipeline import build_pipelines
from src.preparing_data import build_features_and_target, load_and_clean_data

load_dotenv(find_dotenv())


def evaluate_top_k(
    y_true: pd.Series,
    y_proba: pd.Series,
    k_fraction: float = 0.2,
) -> float:
    """Computes churn recall within the top k_fraction highest-risk customers."""
    n_top = max(1, int(len(y_true) * k_fraction))
    top_indices = y_proba.sort_values(ascending=False).index[:n_top]
    total_churners = y_true.sum()
    if total_churners == 0:
        return 0.0
    return float(y_true.loc[top_indices].sum() / total_churners)


def train_and_evaluate(
    pipelines: dict[str, Pipeline],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    k_fraction: float = 0.2,
) -> dict[str, dict[str, object]]:
    """Fits each pipeline and evaluates ROC-AUC and top-k recall."""
    results: dict[str, dict[str, object]] = {}
    recall_key = f"recall_top_{int(k_fraction * 100)}pct"

    for name, pipeline in pipelines.items():
        pipeline.fit(X_train, y_train)
        # Column 1 corresponds to churn class (y = 1).
        test_proba = pd.Series(
            pipeline.predict_proba(X_test)[:, 1],
            index=X_test.index,
        )

        results[name] = {
            "pipeline": pipeline,
            "roc_auc": float(roc_auc_score(y_test, test_proba)),
            recall_key: evaluate_top_k(y_test, test_proba, k_fraction=k_fraction),
        }

    return results


def main() -> None:
    horizon_days = 60
    k_fraction = 0.2
    recall_key = f"recall_top_{int(k_fraction * 100)}pct"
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

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
    experiment_name = os.getenv("MLFLOW_EXPERIMENT_NAME")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    for name, metrics in results.items():
        pipeline = metrics["pipeline"]
        model_path = Path(MODELS_PATHS.get(name, f"models/{name}.joblib"))
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipeline, model_path)

        roc_auc = float(metrics["roc_auc"])
        recall_top_k = float(metrics[recall_key])

        print(
            f"[{name}] ROC-AUC={roc_auc:.4f} | "
            f"Recall@Top{int(k_fraction * 100)}%={recall_top_k:.4f}"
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
                }
            )
            mlflow.log_metrics(
                {
                    "roc_auc": roc_auc,
                    recall_key: recall_top_k,
                }
            )
            mlflow.log_dict({"feature_cols": FEATURE_COLS}, "feature_columns.json")
            mlflow.log_artifact(str(model_path), artifact_path="model")


if __name__ == "__main__":
    main()
