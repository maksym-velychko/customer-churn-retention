from pathlib import Path
import joblib
import pandas as pd

from src.preparing_data import build_features, load_and_clean_data
from src.config import DEFAULT_MODEL_PATH

FEATURE_COLS = [
    'recency_days',
    'frequency',
    'monetary',
    'avg_monetary',
    'tenure_days',
    'purchase_rate',
]

def predict_churn(
    df: pd.DataFrame,
    scoring_date: pd.Timestamp,
    top_fraction: float = 0.2,
    model_path: Path = DEFAULT_MODEL_PATH,
):
    model = joblib.load(DEFAULT_MODEL_PATH)
    features_df = build_features(df=df, cutoff_date=scoring_date)

    probabilities = model.predict_proba(features_df[FEATURE_COLS])[:, 1]

    result = features_df.copy()
    result['churn_proba'] = probabilities
    result = result.sort_values(by='churn_proba', ascending=False).reset_index(drop=True)

    top_count = max(1, int(len(result) * top_fraction))
    result['is_top_risk'] = False
    result.loc[: top_count - 1, 'is_top_risk'] = True

    result['Customer ID'] = result['Customer ID'].astype(int)

    return result

def main() -> None:
    scoring_date = pd.Timestamp('2011-10-01')
    df = load_and_clean_data()
    predictions = predict_churn(df, scoring_date=scoring_date)

    print(f'Scored {len(predictions)} customers as of {scoring_date.date()}')
    print(predictions[['Customer ID', 'recency_days', 'frequency', 'churn_proba', 'is_top_risk']].head(10).to_string(index=False))


if __name__ == '__main__':
    main()
