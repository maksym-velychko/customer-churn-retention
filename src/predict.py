import joblib
import pandas as pd

from src.config import DEFAULT_LOG_REG_PATH, FEATURE_COLS
from src.preparing_data import build_features, load_and_clean_data


def predict_churn(
    df: pd.DataFrame,
    scoring_date: pd.Timestamp,
    top_fraction: float = 0.2,
):
    model = joblib.load(DEFAULT_LOG_REG_PATH)
    features_df = build_features(df=df, cutoff_date=scoring_date)

<<<<<<< HEAD
    # Use scoring_date as cutoff so features use past data only.
=======
    # Use scoring_date as cutoff so past activity cannot leak future data.
>>>>>>> 6706603 (feat(pipeline): add multi-model dict with RandomForest preprocessing)
    probabilities = model.predict_proba(features_df[FEATURE_COLS])[:, 1]

    # Column 1 corresponds to churn class (y = 1), not active retention (y = 0).
    result = features_df.copy()
    result["churn_proba"] = probabilities

    # Sort descending first so slicing [:top_count] selects highest-risk customers.
    result = result.sort_values(by="churn_proba", ascending=False).reset_index(
        drop=True
    )

    # Keep at least 1 customer in the top segment even on small batches.
    top_count = max(1, int(len(result) * top_fraction))
    result["is_top_risk"] = False
    result.loc[: top_count - 1, "is_top_risk"] = True

    # Cast to int for clean display/export (Customer IDs have no NaNs after cleaning).
    result["Customer ID"] = result["Customer ID"].astype(int)

    return result


def main() -> None:
    scoring_date = pd.Timestamp("2011-10-01")
    df = load_and_clean_data()
    predictions = predict_churn(df, scoring_date=scoring_date)

    print(f"Scored {len(predictions)} customers as of {scoring_date.date()}")
    print(
        predictions[
            ["Customer ID", "recency_days", "frequency", "churn_proba", "is_top_risk"]
        ]
        .head(10)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
