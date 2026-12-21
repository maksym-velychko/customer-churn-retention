import pandas as pd
import pytest

from src.config import FEATURE_COLS
from src.preparing_data import build_features_and_target


def _make_transactions() -> pd.DataFrame:
    """Create deterministic raw transactions for cutoff and RFM tests."""
    return pd.DataFrame(
        [
            {
                "Customer ID": 1,
                "Invoice": "INV-1",
                "InvoiceDate": pd.Timestamp("2026-01-01"),
                "LineTotal": 100.0,
            },
            {
                "Customer ID": 1,
                "Invoice": "INV-2",
                "InvoiceDate": pd.Timestamp("2026-01-11"),
                "LineTotal": 200.0,
            },
            # Future transaction relative to cutoff_date (2026-01-20) — must not leak.
            {
                "Customer ID": 1,
                "Invoice": "INV-99",
                "InvoiceDate": pd.Timestamp("2026-02-01"),
                "LineTotal": 999.0,
            },
            {
                "Customer ID": 2,
                "Invoice": "INV-3",
                "InvoiceDate": pd.Timestamp("2026-01-15"),
                "LineTotal": 50.0,
            },
        ]
    )


def test_cutoff_date_prevents_future_leakage():
    tx = _make_transactions()
    cutoff = pd.Timestamp("2026-01-20")

    result = build_features_and_target(tx, cutoff_date=cutoff)
    features, target = result if isinstance(result, tuple) else (result, None)

    row_1 = features.loc[features["Customer ID"] == 1].iloc[0]
    assert row_1["frequency"] == 2
    assert row_1["monetary"] == pytest.approx(300.0)
    assert row_1["recency_days"] == pytest.approx(9.0)

    if target is not None:
        assert len(target) == len(features)


def test_single_purchase_handles_zero_tenure_safely():
    tx = pd.DataFrame(
        [
            {
                "Customer ID": 10,
                "Invoice": "INV-10",
                "InvoiceDate": pd.Timestamp("2026-01-05"),
                "LineTotal": 75.0,
            }
        ]
    )
    cutoff = pd.Timestamp("2026-01-10")

    result = build_features_and_target(tx, cutoff_date=cutoff)
    features = result[0] if isinstance(result, tuple) else result

    assert len(features) == 1
    assert features[FEATURE_COLS].notna().all().all()


def test_empty_transactions_returns_expected_columns():
    empty_tx = pd.DataFrame(
        {
            "Customer ID": pd.Series(dtype="int64"),
            "Invoice": pd.Series(dtype="str"),
            "InvoiceDate": pd.Series(dtype="datetime64[ns]"),
            "LineTotal": pd.Series(dtype="float64"),
        }
    )

    result = build_features_and_target(empty_tx, cutoff_date=pd.Timestamp("2026-01-20"))
    features = result[0] if isinstance(result, tuple) else result

    assert features.empty
    for col in FEATURE_COLS:
        assert col in features.columns
