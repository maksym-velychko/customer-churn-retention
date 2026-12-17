import numpy as np
import pandas as pd
from pathlib import Path

from src.config import SHEET1_PATH, SHEET2_PATH

def build_features(
        df: pd.DataFrame,
        cutoff_date: pd.Timestamp,
    ) -> pd.DataFrame:
    '''Builds customer RFM and activity features strictly before cutoff_date.'''
    
    # Filter strictly before cutoff_date so future transactions never leak into features.
    past = df[df['InvoiceDate'] < cutoff_date].copy()    
    features = (
        past.groupby('Customer ID').agg(
            last_purchase=('InvoiceDate', 'max'),
            frequency=('Invoice', 'nunique'),
            monetary=('LineTotal', 'sum'),
        ).reset_index()
    )
    
    features['recency_days'] = (cutoff_date - features['last_purchase']).dt.days
    features = features.drop(columns=['last_purchase'])

    # Guard against zero frequency even though valid past rows have >= 1 invoice.
    features['avg_monetary'] = np.where(features['frequency'] > 0, features['monetary'] / features['frequency'], 0.0)
    
    first_purchase = past.groupby('Customer ID')['InvoiceDate'].min()
    tenure = (cutoff_date - first_purchase).dt.days
    features['tenure_days'] = features['Customer ID'].map(tenure)

    # Add +1 to recency_days to avoid division by zero when last purchase was on cutoff_date.
    features['purchase_rate'] = features['frequency'] / (features['recency_days'] + 1)

    return features

def build_features_and_target(
        df: pd.DataFrame,
        cutoff_date: pd.Timestamp,
        horizon_days: int = 60,
) -> pd.DataFrame:
    '''Builds customer RFM features before cutoff and churn target over horizon_days. 
       
    Churn (y = 1) means no purchase activity occurred in [cutoff_date, cutoff_date + horizon_days).
    '''
    if horizon_days <= 0:
        raise ValueError('horizon_days must be positive')

    features = build_features(df, cutoff_date)
    horizon_end = cutoff_date + pd.Timedelta(days=horizon_days)
    future = df[(df['InvoiceDate'] >= cutoff_date) & (df['InvoiceDate'] < horizon_end)]

    # Customers with any purchase in the future window are active (y = 0); others churn (y = 1).
    active_in_future = set(future['Customer ID'].unique())
    features['y'] = (~features['Customer ID'].isin(active_in_future)).astype(int)

    return features

def load_and_clean_data(
    sheet1_path: Path = SHEET1_PATH, 
    sheet2_path: Path = SHEET2_PATH
) -> pd.DataFrame:
    '''Loads two dataset sheets and returns a cleaned transaction table.'''
    sheet1 = pd.read_csv(sheet1_path, encoding='latin1', sep=None, engine='python')
    sheet2 = pd.read_csv(sheet2_path, encoding='latin1', sep=None, engine='python')

    # Combine the two periods into a single table with a continuous index
    df = pd.concat([sheet1, sheet2], ignore_index=True)

    # Coerce malformed dates/prices/quantities to NaN/NaT before dropping invalid records.
    df['InvoiceDate'] = pd.to_datetime(
        df['InvoiceDate'], format='%d.%m.%Y %H:%M', errors='coerce'
    )
    df['Price'] = pd.to_numeric(
        df['Price'].astype(str).str.replace(',', '.', regex=False),
        errors='coerce',
    )
    df['Quantity'] = pd.to_numeric(df['Quantity'], errors='coerce')

    df = df.drop_duplicates()
    df = df.dropna(subset=['Customer ID', 'InvoiceDate', 'Price', 'Quantity'])

    # Exclude returns/cancellations (non-positive quantity) and non-positive prices.
    df = df[(df['Quantity'] > 0) & (df['Price'] > 0)].copy()
    df['LineTotal'] = df['Quantity'] * df['Price']

    return df