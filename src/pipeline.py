import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler


def build_pipeline():
    """
    Builds a scikit-learn pipeline for preprocessing and modeling.
    Returns:
        pipeline: A scikit-learn Pipeline object that includes preprocessing and a logistic regression model.
    """
    # Skewed positive metrics benefit from log1p before standardization.
    log_columns = ["frequency", "monetary", "avg_monetary", "purchase_rate"]
    linear_columns = ["recency_days", "tenure_days"]

    # Median imputation resists heavy-tail outliers and avoids NaNs entering log1p.
    log_transformer = Pipeline(
        steps=(
            ("imputer", SimpleImputer(strategy="median")),
            ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("scaler", StandardScaler()),
        )
    )

    numerical_transformer = Pipeline(
        steps=(
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        )
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("log_transformer", log_transformer, log_columns),
            ("numerical_transformer", numerical_transformer, linear_columns),
        ]
    )

    # Higher max_iter ensures convergence across scaled features with fixed seed for reproducibility.
    pipeline = Pipeline(
        steps=(
            ("preprocessor", preprocessor),
            ("model", LogisticRegression(max_iter=1000, random_state=42)),
        )
    )

    return pipeline
