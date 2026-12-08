"""Builds the authoritative CSE trading calendar and cleaned daily market indices/stats/ratios."""

from __future__ import annotations
from typing import Dict, Any
import numpy as np
import pandas as pd

from src.v2.config_loader import RAW_STOCK_DIR, DATA_V2_DIR


def load_daily_indices() -> pd.DataFrame:
    """Parse 07Market Indices - Daily.xls cleanly, handling dual header rows and duplicate 2010-06-30."""
    path = RAW_STOCK_DIR / "07Market Indices - Daily.xls"
    df_raw = pd.read_excel(path, sheet_name="Index", header=None, engine="calamine")

    col_names = []
    for c in range(df_raw.shape[1]):
        r3 = str(df_raw.iloc[3, c]).strip() if pd.notna(df_raw.iloc[3, c]) else ""
        r4 = str(df_raw.iloc[4, c]).strip() if pd.notna(df_raw.iloc[4, c]) else ""
        name = r4 if r4 else (r3 if r3 else ("date" if c == 0 else f"col_{c}"))
        col_names.append(name)

    df = df_raw.iloc[5:].copy()
    df.columns = col_names
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df[df["date"].notna()].copy()

    rename_map = {
        "All Share Price Index": "aspi",
        "Milanka Price Index": "milanka",
        "S&P Sri Lanka 20": "sp_sl20",
        "Banks Finance & Insurance": "idx_bfi",
        "Beverage, Food & Tobacco": "idx_bft",
        "Diversified": "idx_div",
        "Hotels & Travels": "idx_hotels",
        "Manufacturing": "idx_mfg",
    }
    for old, new in rename_map.items():
        if old in df.columns:
            df.rename(columns={old: new}, inplace=True)

    for c in df.columns:
        if c != "date":
            df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df[df["aspi"].notna() & (df["aspi"] > 0)].copy()
    dup_count = int(df["date"].duplicated().sum())
    df = df.drop_duplicates(subset=["date"], keep="first").sort_values("date").reset_index(drop=True)

    df["aspi_log_return"] = np.log(df["aspi"] / df["aspi"].shift(1))
    df["aspi_simple_return"] = df["aspi"].pct_change()
    if "sp_sl20" in df.columns:
        df["sp_sl20_log_return"] = np.log(df["sp_sl20"] / df["sp_sl20"].shift(1))
        df["sp_sl20_simple_return"] = df["sp_sl20"].pct_change()
    df.attrs["duplicate_dates_removed"] = dup_count
    return df


def load_daily_market_stats() -> pd.DataFrame:
    """Parse 11Market Statistics-Daily.xls and normalize 2025 unit shift (Rs Mn -> Rs, '000 shares -> shares)."""
    path = RAW_STOCK_DIR / "11Market Statistics-Daily.xls"
    df_raw = pd.read_excel(path, sheet_name="stats", header=None, engine="calamine")
    df = df_raw.iloc[5:].copy()
    out = pd.DataFrame({
        "date": pd.to_datetime(df.iloc[:, 0], errors="coerce"),
        "market_turnover_raw": pd.to_numeric(df.iloc[:, 4], errors="coerce"),
        "market_shares_raw": pd.to_numeric(df.iloc[:, 8], errors="coerce"),
        "market_trades": pd.to_numeric(df.iloc[:, 9], errors="coerce"),
        "market_cap_raw": pd.to_numeric(df.iloc[:, 10], errors="coerce"),
    })
    out = out[out["date"].notna()].drop_duplicates(subset=["date"], keep="first").sort_values("date").reset_index(drop=True)

    # Prior to 2025-01-01, turnover and market cap are in Rs. Mn and shares are in '000.
    pre_2025 = out["date"] < pd.Timestamp("2025-01-01")
    out["market_turnover_rs"] = np.where(pre_2025, out["market_turnover_raw"] * 1e6, out["market_turnover_raw"])
    out["market_shares"] = np.where(pre_2025, out["market_shares_raw"] * 1e3, out["market_shares_raw"])
    out["market_cap_rs"] = np.where(pre_2025, out["market_cap_raw"] * 1e6, out["market_cap_raw"])
    return out[["date", "market_turnover_rs", "market_shares", "market_trades", "market_cap_rs"]]


def load_daily_market_ratios() -> pd.DataFrame:
    """Parse 10Market Ratios - Daily.xls (PER, PBV, DY)."""
    path = RAW_STOCK_DIR / "10Market Ratios - Daily.xls"
    df_raw = pd.read_excel(path, sheet_name="MPER", header=None, engine="calamine")
    df = df_raw.iloc[4:, :4].copy()
    df.columns = ["date", "market_per", "market_pbv", "market_dy"]
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    for c in ["market_per", "market_pbv", "market_dy"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df[df["date"].notna()].drop_duplicates(subset=["date"], keep="first").sort_values("date").reset_index(drop=True)
    return df


def build_trading_calendar_and_indices() -> Dict[str, Any]:
    """Combine indices, daily market stats, and market ratios into the authoritative CSE trading calendar."""
    df_idx = load_daily_indices()
    df_stats = load_daily_market_stats()
    df_ratios = load_daily_market_ratios()

    df_cal = df_idx.merge(df_stats, on="date", how="left").merge(df_ratios, on="date", how="left")
    df_cal = df_cal.sort_values("date").reset_index(drop=True)
    df_cal["session_idx"] = np.arange(len(df_cal), dtype=int)
    df_cal["calendar_gap_days"] = df_cal["date"].diff().dt.days.fillna(1).astype(int)
    df_cal["is_post_closure_ge_5d"] = df_cal["calendar_gap_days"] >= 5
    df_cal["date_str"] = df_cal["date"].dt.strftime("%Y-%m-%d")

    # Save full 1985-2025 indices + 2000-2025 focused calendar
    keep_cols = [
        "session_idx", "date", "date_str", "calendar_gap_days", "is_post_closure_ge_5d",
        "aspi", "aspi_log_return", "aspi_simple_return",
        "milanka", "sp_sl20", "sp_sl20_log_return", "sp_sl20_simple_return",
        "market_turnover_rs", "market_shares", "market_trades", "market_cap_rs",
        "market_per", "market_pbv", "market_dy",
    ]
    keep_cols = [c for c in keep_cols if c in df_cal.columns]
    df_out = df_cal[keep_cols].copy()
    df_out.to_parquet(DATA_V2_DIR / "market_indices.parquet", index=False)

    df_2000 = df_out[df_out["date"] >= "2000-01-01"].copy().reset_index(drop=True)
    df_2000["session_idx_2000"] = np.arange(len(df_2000), dtype=int)
    df_2000.to_parquet(DATA_V2_DIR / "trading_calendar.parquet", index=False)

    summary = {
        "full_indices_rows": int(len(df_out)),
        "full_date_min": str(df_out["date"].min().date()),
        "full_date_max": str(df_out["date"].max().date()),
        "calendar_2000_2025_sessions": int(len(df_2000)),
        "sp_sl20_non_null_2000_2025": int(df_2000["sp_sl20"].notna().sum()),
        "sp_sl20_start_date": str(df_2000.loc[df_2000["sp_sl20"].notna(), "date"].min().date()),
        "duplicate_dates_removed": int(df_idx.attrs.get("duplicate_dates_removed", 0)),
        "missing_turnover_2000_2025": int(df_2000["market_turnover_rs"].isna().sum()),
        "missing_per_2000_2025": int(df_2000["market_per"].isna().sum()),
    }
    return summary


if __name__ == "__main__":
    print(build_trading_calendar_and_indices())
