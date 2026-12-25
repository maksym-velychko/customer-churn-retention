import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from xgboost import XGBClassifier

LOG_COLUMNS = ["frequency", "monetary", "avg_monetary", "purchase_rate"]
LINEAR_COLUMNS = ["recency_days", "tenure_days"]


def _build_preprocessor(to_scale: bool) -> ColumnTransformer:
    """Builds a ColumnTransformer for log and linear RFM features."""
    log_steps = [
        ("imputer", SimpleImputer(strategy="median")),
        ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
    ]

    linear_steps = [
        ("imputer", SimpleImputer(strategy="median")),
    ]

    # Scale both groups only for linear models that are sensitive to feature magnitude.
    if to_scale:
        log_steps.append(("scaler", StandardScaler()))
        linear_steps.append(("scaler", StandardScaler()))

    return ColumnTransformer(
        transformers=[
            ("log_transformer", Pipeline(steps=log_steps), LOG_COLUMNS),
            ("numerical_transformer", Pipeline(steps=linear_steps), LINEAR_COLUMNS),
        ]
    )


def build_pipelines() -> dict[str, Pipeline]:
    """Builds pipelines for Logistic Regression, Random Forest, and XGBoost."""
    linear_preprocessor = _build_preprocessor(to_scale=True)
    tree_preprocessor = _build_preprocessor(to_scale=False)

    # Higher max_iter aids convergence on scaled features with a fixed seed.
    log_reg_pipeline = Pipeline(
        steps=(
            ("preprocessor", linear_preprocessor),
            ("log_reg", LogisticRegression(max_iter=1000, random_state=42)),
        )
    )

    # Random Forest baseline with 300 trees and fixed seed for reproducibility.
    random_forest_pipeline = Pipeline(
        steps=(
            ("preprocessor", tree_preprocessor),
            (
                "random_forest",
                RandomForestClassifier(n_estimators=300, random_state=42),
            ),
        )
    )

    # XGBoost baseline with 300 trees and fixed seed for reproducibility.
    xgboost_pipeline = Pipeline(
        steps=(
            ("preprocessor", tree_preprocessor),
            (
                "xgboost",
                XGBClassifier(
                    n_estimators=300,
                    random_state=42,
                    eval_metric="logloss",
                    max_depth=4,
                ),
            ),
        )
    )

    return {
        "log_reg_pipeline": log_reg_pipeline,
        "random_forest_pipeline": random_forest_pipeline,
        "xgboost_pipeline": xgboost_pipeline,
    }
