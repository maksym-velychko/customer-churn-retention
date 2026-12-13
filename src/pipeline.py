import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression

def build_pipeline():
    '''
    Builds a scikit-learn pipeline for preprocessing and modeling.
    Returns:
        pipeline: A scikit-learn Pipeline object that includes preprocessing and a logistic regression model.
    '''
    log_columns = ['frequency', 'monetary', 'avg_monetary', 'purchase_rate']
    linear_columns = ['recency_days', 'tenure_days']

    # Create a log transformer that imputes missing values, applies log transformation, and scales the features
    log_transformer = Pipeline(
        steps=(
            ('imputer', SimpleImputer(strategy='median')),
            ('log1p', FunctionTransformer(np.log1p, feature_names_out='one-to-one')),
            ('scaler', StandardScaler())
        )
    )

    # Create a numerical transformer that imputes missing values and scales the features
    numerical_transformer = Pipeline(
        steps=(
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler()),
        )
    )

    # Create a column transformer that applies the numerical transformer to the specified numeric features
    preprocessor = ColumnTransformer(
        transformers=[
            ('log_transformer', log_transformer, log_columns),
            ('numerical_transformer', numerical_transformer, linear_columns),
        ]
    )

    # Create a pipeline that combines the preprocessor and model
    pipeline = Pipeline(
        steps=(
            ('preprocessor', preprocessor),
            ('model', LogisticRegression(max_iter=1000, random_state=42)),
        )
    )

    return pipeline