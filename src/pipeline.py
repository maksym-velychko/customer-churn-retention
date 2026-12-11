from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression

def build_pipeline():
    '''
    Builds a scikit-learn pipeline for preprocessing and modeling.
    Returns:
        pipeline: A scikit-learn Pipeline object that includes preprocessing and a logistic regression model.
    '''
    numeric_features = ['frequency', 'monetary', 'recency_days']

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
            ('numerical', numerical_transformer, numeric_features),
        ]
    )

    # Create a pipeline that combines the preprocessor and model
    pipeline = Pipeline(
        steps=(
            ('preprocessor', preprocessor),
            ('model', LogisticRegression()),
        )
    )

    return pipeline