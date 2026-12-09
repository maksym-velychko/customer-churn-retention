import pandas as pd
from pathlib import Path

from src.config import SHEET1_PATH, SHEET2_PATH

def load_and_clean_data(
    sheet1_path: Path = SHEET1_PATH, 
    sheet2_path: Path = SHEET2_PATH
) -> pd.DataFrame:
    '''Loads two dataset sheets and returns a cleaned transaction table.'''
    sheet1 = pd.read_csv(sheet1_path, encoding='latin1', sep=None, engine='python')
    sheet2 = pd.read_csv(sheet2_path, encoding='latin1', sep=None, engine='python')

    # Combine the two periods into a single table with a continuous index
    df = pd.concat([sheet1, sheet2], ignore_index=True)

    # Bring the date and price to the correct types; invalid values become NaT/NaN
    df['InvoiceDate'] = pd.to_datetime(
        df['InvoiceDate'], format='%d.%m.%Y %H:%M', errors='coerce'
    )
    df['Price'] = pd.to_numeric(
        df['Price'].astype(str).str.replace(',', '.', regex=False),
        errors='coerce',
    )

    # Remove duplicates and records without customer, date or valid price
    df = df.drop_duplicates()
    df = df.dropna(subset=['Customer ID', 'InvoiceDate', 'Price'])

    # Filter out returns/cancellations and invalid prices at the initial cleaning stage.
    df = df[(df['Quantity'] > 0) & (df['Price'] > 0)].copy()
    df['LineTotal'] = df['Quantity'] * df['Price']

    return df