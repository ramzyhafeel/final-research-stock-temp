"""
tests/test_preprocessing.py
Unit tests for data preprocessing, schema validation, and date integrity.
"""

import pytest
import pandas as pd
from pathlib import Path

WORKSPACE_DIR = Path(__file__).resolve().parent.parent
STOCK_DATA = WORKSPACE_DIR / "data" / "processed" / "cleaned_stock_data.parquet"
EVENTS_DATA = WORKSPACE_DIR / "data" / "processed" / "cleaned_political_events.parquet"
INDICES_DATA = WORKSPACE_DIR / "data" / "processed" / "market_indices.parquet"

def test_stock_data_schema():
    assert STOCK_DATA.exists(), f"Missing {STOCK_DATA}"
    df = pd.read_parquet(STOCK_DATA)
    required_cols = ["date", "stock_symbol", "company_name", "sector", "close_price", "trading_volume"]
    for col in required_cols:
        assert col in df.columns, f"Missing required column: {col}"
    assert len(df) > 50000, "Cleaned stock data should have at least 50k records"
    assert df["stock_symbol"].nunique() >= 50, "Should have at least 50 unique securities"

def test_stock_data_no_duplicates():
    df = pd.read_parquet(STOCK_DATA)
    dup_count = df.duplicated(subset=["date", "stock_symbol"]).sum()
    assert dup_count == 0, f"Found {dup_count} duplicate date+stock_symbol records"

def test_political_events_categories():
    assert EVENTS_DATA.exists(), f"Missing {EVENTS_DATA}"
    df = pd.read_parquet(EVENTS_DATA)
    required_cols = ["event_id", "event_date", "event_category", "event_title", "source_name"]
    for col in required_cols:
        assert col in df.columns, f"Missing required event column: {col}"
    
    unique_cats = set(df["event_category"].unique())
    expected_cats = {"GOVERNMENT_POLICY", "POLITICAL_ARREST", "ELECTION"}
    assert expected_cats.issubset(unique_cats), f"Missing categories: {expected_cats - unique_cats}"
    assert len(df) >= 100, "Political events should have at least 100 verified entries"

def test_market_indices():
    assert INDICES_DATA.exists(), f"Missing {INDICES_DATA}"
    df = pd.read_parquet(INDICES_DATA)
    assert "date" in df.columns
    assert "aspi" in df.columns
    assert "aspi_return" in df.columns
    assert len(df) >= 5000, "Should have historical ASPI records"
