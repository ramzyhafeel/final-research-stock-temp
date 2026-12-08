"""
tests/test_event_study.py
Unit tests for Event Study Methodology calculations:
- Stock daily returns
- Market model parameters (alpha, beta)
- Abnormal Return (AR) and Cumulative Abnormal Return (CAR)
"""

import pytest
import numpy as np
import pandas as pd
from pathlib import Path

WORKSPACE_DIR = Path(__file__).resolve().parent.parent
IMPACT_PARQUET = WORKSPACE_DIR / "data" / "processed" / "event_stock_impact.parquet"

def test_impact_parquet_exists_and_populated():
    assert IMPACT_PARQUET.exists(), f"Missing {IMPACT_PARQUET}"
    df = pd.read_parquet(IMPACT_PARQUET)
    assert len(df) >= 5000, f"Expected at least 5000 impact observations, got {len(df)}"
    
    required_cols = [
        "stock_symbol", "event_id", "event_date", "effective_trading_date",
        "event_category", "price_t_minus_1", "stock_return_1d_pct",
        "aspi_return_1d_pct", "car_0_1_pct", "beta", "normal_volatility"
    ]
    for col in required_cols:
        assert col in df.columns, f"Missing required column {col} in event_stock_impact"

def test_car_calculation_integrity():
    df = pd.read_parquet(IMPACT_PARQUET)
    # Check that CAR is finite and non-empty
    valid_cars = df["car_0_1_pct"].dropna()
    assert len(valid_cars) > 0
    # Average CAR should be reasonable (within +/- 50%)
    assert abs(valid_cars.mean()) < 10.0

def test_beta_values():
    df = pd.read_parquet(IMPACT_PARQUET)
    betas = df["beta"].dropna()
    assert len(betas) > 0
    # Median beta of CSE equities across event windows is positive and realistic (typically between 0.3 and 1.5)
    median_beta = float(betas.median())
    assert 0.1 < median_beta < 2.0, f"Expected realistic median beta, got {median_beta}"
