import pandas as pd

from src.preparing_data import load_and_clean_data, build_features_and_target

df = load_and_clean_data()
builded_df = build_features_and_target(df, cutoff_date=pd.Timestamp("2010-09-01"))

print("Shape:", builded_df.shape)
print("\nDtypes:\n", builded_df.dtypes)
print("\nDescribe:\n", builded_df.describe().T[["count", "mean", "std", "min", "50%", "max"]])