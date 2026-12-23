import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

LOG_COLUMNS = ["frequency", "monetary", "avg_monetary", "purchase_rate"]
LINEAR_COLUMNS = ["recency_days", "tenure_days"]


def _build_preprocessor(to_scale: bool) -> ColumnTransformer:
    """
<<<<<<< HEAD
    Builds a scikit-learn pipeline for preprocessing and modeling.
    Returns:
        pipeline: Pipeline with preprocessing and logistic regression.
=======
    Builds a ColumnTransformer for log and linear RFM features.
>>>>>>> 6706603 (feat(pipeline): add multi-model dict with RandomForest preprocessing)
    """
    log_steps = [
        ("imputer", SimpleImputer(strategy="median")),
        ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
    ]

    linear_steps = [
        ("imputer", SimpleImputer(strategy="median")),
    ]

    # If scaling is enabled, add a StandardScaler to both log and linear steps.
    if to_scale:
        log_steps.append(("scaler", StandardScaler()))
        linear_steps.append(("scaler", StandardScaler()))

    preprocessor = ColumnTransformer(
        transformers=[
            ("log_transformer", Pipeline(steps=log_steps), LOG_COLUMNS),
            ("numerical_transformer", Pipeline(steps=linear_steps), LINEAR_COLUMNS),
        ]
    )

<<<<<<< HEAD
    # Higher max_iter aids convergence on scaled features (fixed seed).
    pipeline = Pipeline(
=======
    return preprocessor


def build_pipelines() -> dict[str, Pipeline]:
    """
    Returns a dict of pipelines:
    1. Logistic Regression with preprocessing.
    2. Random Forest (300 trees, seed 42) with preprocessing..
    """
    linear_preprocessor = _build_preprocessor(to_scale=True)
    tree_preprocessor = _build_preprocessor(to_scale=False)

    # Higher max_iter aids convergence on scaled features.
    log_reg_pipeline = Pipeline(
>>>>>>> 6706603 (feat(pipeline): add multi-model dict with RandomForest preprocessing)
        steps=(
            ("preprocessor", linear_preprocessor),
            ("log_reg", LogisticRegression(max_iter=1000, random_state=42)),
        )
    )

    # Random Forest baseline with 300 trees and fixed seed.
    random_forest_pipeline = Pipeline(
        steps=(
            ("preprocessor", tree_preprocessor),
            (
                "random_forest",
                RandomForestClassifier(n_estimators=300, random_state=42),
            ),
        )
    )

    return {
        "log_reg_pipeline": log_reg_pipeline,
        "random_forest_pipeline": random_forest_pipeline,
    }
