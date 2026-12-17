import joblib

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score

from src.config import BASE_DIR
from src.preparing_data import build_features_and_target, load_and_clean_data
from src.pipeline import build_pipeline

def evaluate_top_k(
        y_true: pd.Series,
        y_proba: pd.Series,
        k_fraction: float = 0.2,
) -> float:
    '''Evaluates the recall of the top k_fraction of predicted churners.
    Args:
        y_true: True binary labels (1 for churn, 0 for active).
        y_proba: Predicted probabilities of churn.
        k_fraction: Fraction of top predicted churners to evaluate.
    Returns:
        Recall of the top k_fraction predicted churners.
    '''

    # Determine the number of top predicted churners to evaluate
    n_top = max(1, int(len(y_true) * k_fraction))

    # Get the indices of the top predicted churners
    top_indices = y_proba.sort_values(ascending=False).index[:n_top]
    total_churners = y_true.sum()

    if total_churners == 0:
        return 0.0

    return float(y_true.iloc[top_indices].sum() / total_churners)

def train_and_evaluate(
    df: pd.DataFrame,
    pipeline: Pipeline,
    train_cutoff: pd.Timestamp,
    test_cutoff: pd.Timestamp,
    feature_cols: list[str],
    horizon_days: int = 60,
    k_fraction: float = 0.2
) -> dict[str, float]:
    '''Trains the model on the training set and evaluates it on the test set.
    Args:
        df: The full transaction DataFrame.
        pipeline: A scikit-learn Pipeline object for training and prediction.
        train_cutoff: Cutoff date for the training set.
        test_cutoff: Cutoff date for the test set.
        feature_cols: List of feature column names to use for training.
        horizon_days: Number of days to look ahead for churn evaluation.
        k_fraction: Fraction of top predicted churners to evaluate recall on.
    Returns:
        A dictionary containing the ROC AUC score and recall of the top k_fraction predicted churners.
    '''
    train_df = build_features_and_target(df, train_cutoff, horizon_days)
    test_df = build_features_and_target(df, test_cutoff, horizon_days)

    X_train, y_train = train_df[feature_cols], train_df['y']
    X_test, y_test = test_df[feature_cols], test_df['y']

    pipeline.fit(X_train, y_train)
    # Predict probabilities for the positive class (churn) on the test set
    test_proba = pd.Series(pipeline.predict_proba(X_test)[:, 1], index=X_test.index)

    # Extract feature names and coefficients from the trained model
    preprocessor = pipeline.named_steps['preprocessor']
    model = pipeline.named_steps['model']

    # Get feature names and coefficients
    feature_names = preprocessor.get_feature_names_out()
    coefs = model.coef_[0]  # Assuming binary classification, we take the first (and only) row of coefficients

    coefs_dataframe = pd.DataFrame(
        {
            'features': feature_names,
            'coef': coefs,
            'abs_coef': np.abs(coefs),
        }
    ).sort_values('abs_coef', ascending=False)

    return {
        'X_train_shape': X_train.shape,
        'X_test_shape': X_test.shape,
        'y_train_mean': y_train.mean(),
        'y_test_mean': y_test.mean(),
        'roc_auc': float(roc_auc_score(y_test, test_proba)),
        f'recall_top_{int(k_fraction * 100)}pct': evaluate_top_k(y_test, test_proba),
        'coefs_dataframe': coefs_dataframe,
        'intercept': model.intercept_[0],
    }

def main() -> None:
    horizon_days = 60
    train_cutoff = pd.Timestamp('2011-03-01')
    test_cutoff = pd.Timestamp('2011-09-01')
    feature_cols = ['recency_days', 'frequency', 'monetary', 'avg_monetary', 'tenure_days', 'purchase_rate']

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

    joblib.dump(pipeline, f'{BASE_DIR}/models/pipeline.joblib')

    print(f'Train shape: {training_result['X_train_shape']}, churn rate: {training_result['y_train_mean']:.3f}')
    print(f'Test shape:  {training_result['X_test_shape']}, churn rate: {training_result['y_test_mean']:.3f}')
    print(f'ROC-AUC:          {training_result['roc_auc']:.4f}')
    print(f'Recall@Top20%:    {training_result['recall_top_20pct']:.4f}')
    print(f'\nIntercept: {training_result['intercept']:.4f}')
    print(training_result['coefs_dataframe'])


if __name__ == '__main__':
    main()