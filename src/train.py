import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score

from src.preparing_data import build_features_and_target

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
    top_indices = y_proba.sort_value(ascending=False).index[:n_top]
    total_churners = y_true.sum()

    if total_churners == 0:
        return 0.0

    return float(y_true.loc(top_indices).sum() / total_churners)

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
    test_proba = pd.Series(pipeline.predict_proba(X_test, y_test)[:, 1], index=X_test.index)

    return {
        'roc_auc': float(roc_auc_score(y_test, test_proba)),
        f'recall_top_{int(k_fraction * 100)}pct': evaluate_top_k(y_test, test_proba)
    }