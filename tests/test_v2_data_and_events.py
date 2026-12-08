"""Phase 16 Tests: CSE Data Cleaning, Split Adjustments, Trading Calendar & Master Event Alignment."""

import pandas as pd
import numpy as np
from src.v2.config_loader import DATA_V2_DIR


def test_cleaned_stock_integrity():
    df = pd.read_parquet(DATA_V2_DIR / "cleaned_stock_data.parquet")
    assert len(df) == 1234429
    assert df["stock_symbol"].nunique() == 397
    # No non-equity suffixes (W/D/P/R/U)
    suffixes = df["stock_symbol"].str.extract(r"\.([A-Z])\d+$")[0]
    assert set(suffixes.dropna().unique()).issubset({"N", "X", "Y", "Z"})
    assert df["adj_close"].isna().sum() == 0
    assert (df["adj_close"] > 0).all()

    # Check JKH.N0000 split adjustment continuity on 2024-11-06 (was ~ -2.30 unadjusted)
    jkh = df[df["stock_symbol"] == "JKH.N0000"].sort_values("date")
    row_split = jkh[pd.to_datetime(jkh["date"]) == pd.Timestamp("2024-11-06")]
    assert len(row_split) == 1
    assert abs(float(row_split["log_return"].iloc[0])) < 0.05


def test_trading_calendar_and_indices():
    df_cal = pd.read_parquet(DATA_V2_DIR / "trading_calendar.parquet")
    assert len(df_cal) == 6198
    assert df_cal["date"].is_monotonic_increasing
    assert df_cal["date"].is_unique
    # S&P SL20 missing strictly before 2012-06-27
    pre_sp = df_cal[df_cal["date"] < pd.Timestamp("2012-06-27")]
    assert pre_sp["sp_sl20"].isna().all()
    post_sp = df_cal[df_cal["date"] >= pd.Timestamp("2012-06-27")]
    assert post_sp["sp_sl20"].notna().all()


def test_master_events_rule_b_alignment():
    df_ev = pd.read_parquet(DATA_V2_DIR / "master_events.parquet")
    assert len(df_ev) == 142
    assert df_ev["event_id"].is_unique
    assert df_ev["event_cluster_id"].nunique() == 131

    ev_dt = pd.to_datetime(df_ev["event_date"])
    t0_b = pd.to_datetime(df_ev["t0_date"])
    t0_a = pd.to_datetime(df_ev["rule_a_t0_date_str"])
    # Rule B strictly post-event date
    assert (t0_b > ev_dt).all()
    assert (df_ev["reaction_gap_days"] >= 1).all()
    # Rule A sensitivity allows same-day (>=)
    assert (t0_a >= ev_dt).all()
    assert (df_ev["rule_a_reaction_gap_days"] == 0).sum() > 0
