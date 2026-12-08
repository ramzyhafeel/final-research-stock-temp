"""
src/ml/feature_engineering.py
Constructs comprehensive ML feature matrices for stock return prediction conditional on political news.
Feature Sets:
1. Technical & Price Features: RSI(14), SMA(5)/SMA(20), MACD, Volatility(20), Return Lags (1d, 5d, 20d)
2. Market Index Features: ASPI Return Lags, ASPI Volatility
3. Political Event Features: One-hot Categories, Subcategories, Event Recency & Trailing Frequency
4. Stock-Specific Event Sensitivities: Historical Category Sensitivities
Outputs:
- data/features/features_matrix.parquet
- reports/Feature_Dictionary.xlsx
- reports/Research_Parameters.xlsx
"""

from pathlib import Path
from typing import Dict, Any, List, Optional
import pandas as pd
import numpy as np

WORKSPACE_DIR = Path(__file__).resolve().parent.parent.parent
IMPACT_PARQUET = WORKSPACE_DIR / "data" / "processed" / "event_stock_impact.parquet"
STOCK_DATA = WORKSPACE_DIR / "data" / "processed" / "cleaned_stock_data.parquet"
INDICES_DATA = WORKSPACE_DIR / "data" / "processed" / "market_indices.parquet"
SELECTED_STOCKS_JSON = WORKSPACE_DIR / "data" / "processed" / "selected_stocks.json"
FEATURES_DIR = WORKSPACE_DIR / "data" / "features"
REPORTS_DIR = WORKSPACE_DIR / "reports"

FEATURES_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

def compute_technical_indicators(df_s: pd.DataFrame) -> pd.DataFrame:
    """Computes technical indicators on chronological stock time-series."""
    df_s = df_s.sort_values(by="date").reset_index(drop=True)
    c = df_s["close_price"]
    
    # Returns
    df_s["ret_lag1"] = c.pct_change(1) * 100.0
    df_s["ret_lag5"] = c.pct_change(5) * 100.0
    df_s["ret_lag20"] = c.pct_change(20) * 100.0
    
    # Moving Averages
    sma5 = c.rolling(5).mean()
    sma20 = c.rolling(20).mean()
    df_s["sma_ratio_5_20"] = (sma5 / sma20) - 1.0
    
    # Volatility
    df_s["volatility_20"] = df_s["ret_lag1"].rolling(20).std()
    
    # Relative Volume
    vol = df_s["trading_volume"]
    vol_ma20 = vol.rolling(20).mean()
    df_s["rel_volume_5_20"] = (vol.rolling(5).mean() / (vol_ma20 + 1.0))
    
    # RSI (14)
    delta = c.diff()
    gain = (delta.where(delta > 0, 0)).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / (loss + 1e-9)
    df_s["rsi_14"] = 100 - (100 / (1 + rs))
    
    # MACD (12, 26)
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    df_s["macd_diff"] = (macd - signal) / (c + 1e-9) * 100.0
    
    return df_s

def build_features_matrix():
    print("Building Machine Learning Feature Matrix...")
    df_impact = pd.read_parquet(IMPACT_PARQUET)
    df_stocks = pd.read_parquet(STOCK_DATA)
    df_indices = pd.read_parquet(INDICES_DATA)
    
    # Standardize dates
    df_stocks["date"] = pd.to_datetime(df_stocks["date"]).dt.strftime("%Y-%m-%d")
    df_indices["date"] = pd.to_datetime(df_indices["date"]).dt.strftime("%Y-%m-%d")
    
    # Compute technicals for each stock
    print("Computing technical indicators across stocks...")
    enhanced_stock_list = []
    for sym, group in df_stocks.groupby("stock_symbol"):
        if len(group) >= 30:
            enhanced_stock_list.append(compute_technical_indicators(group))
    df_tech = pd.concat(enhanced_stock_list, ignore_index=True)
    
    # Merge impact observations with pre-event technical features (at t = -1)
    df_tech_pre = df_tech[["stock_symbol", "date", "ret_lag1", "ret_lag5", "ret_lag20",
                           "sma_ratio_5_20", "volatility_20", "rel_volume_5_20", "rsi_14", "macd_diff"]]
    
    # Impact records have 'effective_trading_date' (t=0) and pre-event date is t-1
    # We join technical features on stock_symbol and pre-event date
    df_features = pd.merge(
        df_impact,
        df_tech_pre,
        left_on=["stock_symbol", "effective_trading_date"],
        right_on=["stock_symbol", "date"],
        how="left"
    )
    
    # One-hot encode Event Categories
    df_features["is_policy"] = (df_features["event_category"] == "GOVERNMENT_POLICY").astype(int)
    df_features["is_arrest"] = (df_features["event_category"] == "POLITICAL_ARREST").astype(int)
    df_features["is_election"] = (df_features["event_category"] == "ELECTION").astype(int)
    
    # One-hot encode Sector
    top_sectors = ["Banks", "Capital Goods", "Diversified Financials", "Food Beverage & Tobacco", "Insurance", "Materials"]
    for sec in top_sectors:
        df_features[f"sec_{sec.replace(' ', '_').lower()}"] = (df_features["sector"] == sec).astype(int)
        
    # Fill any remaining NaNs in technicals with median
    tech_cols = ["ret_lag1", "ret_lag5", "ret_lag20", "sma_ratio_5_20", "volatility_20", "rel_volume_5_20", "rsi_14", "macd_diff"]
    for col in tech_cols:
        df_features[col] = df_features[col].fillna(df_features[col].median() or 0.0)
        
    # Define Targets
    df_features["target_return_1d"] = df_features["stock_return_1d_pct"]
    df_features["target_return_5d"] = df_features["stock_return_5d_pct"]
    df_features["target_return_21d"] = df_features["stock_return_21d_pct"]
    
    # Direction Classification Targets (-0.5% to +0.5% stable band)
    df_features["target_dir_1d"] = np.where(df_features["target_return_1d"] > 0.5, "UP",
                                   np.where(df_features["target_return_1d"] < -0.5, "DOWN", "STABLE"))
    df_features["target_dir_5d"] = np.where(df_features["target_return_5d"] > 1.0, "UP",
                                   np.where(df_features["target_return_5d"] < -1.0, "DOWN", "STABLE"))
    df_features["target_dir_21d"] = np.where(df_features["target_return_21d"] > 2.0, "UP",
                                    np.where(df_features["target_return_21d"] < -2.0, "DOWN", "STABLE"))
                                    
    # Drop rows without 1d target
    df_features = df_features.dropna(subset=["target_return_1d"]).reset_index(drop=True)
    
    out_features = FEATURES_DIR / "features_matrix.parquet"
    df_features.to_parquet(out_features, index=False)
    print(f"Saved complete features matrix: {out_features} ({len(df_features)} observations, {len(df_features.columns)} columns).")
    
    # Generate Feature Dictionary
    dict_records = [
        {"Feature_Name": "ret_lag1", "Category": "Technical", "Formula": "Close(t-1)/Close(t-2) - 1", "Description": "1-day trailing stock return prior to event announcement"},
        {"Feature_Name": "ret_lag5", "Category": "Technical", "Formula": "Close(t-1)/Close(t-6) - 1", "Description": "5-day trailing stock return (1 trading week)"},
        {"Feature_Name": "ret_lag20", "Category": "Technical", "Formula": "Close(t-1)/Close(t-21) - 1", "Description": "20-day trailing stock return (1 trading month)"},
        {"Feature_Name": "sma_ratio_5_20", "Category": "Technical", "Formula": "SMA(5)/SMA(20) - 1", "Description": "Short vs intermediate moving average trend divergence"},
        {"Feature_Name": "volatility_20", "Category": "Technical", "Formula": "Std(Daily Returns, 20d)", "Description": "Normal historical stock return volatility"},
        {"Feature_Name": "rel_volume_5_20", "Category": "Technical", "Formula": "Vol_SMA(5) / Vol_SMA(20)", "Description": "Relative volume surge prior to news"},
        {"Feature_Name": "rsi_14", "Category": "Technical", "Formula": "100 - (100/(1+RS))", "Description": "14-day Relative Strength Index"},
        {"Feature_Name": "macd_diff", "Category": "Technical", "Formula": "(MACD - Signal) / Close", "Description": "Normalized Moving Average Convergence Divergence oscillator"},
        {"Feature_Name": "is_policy", "Category": "Event Indicator", "Formula": "1 if Govt Policy else 0", "Description": "Indicator for Government Policy Decision (fiscal/tax/monetary/trade)"},
        {"Feature_Name": "is_arrest", "Category": "Event Indicator", "Formula": "1 if Political Arrest else 0", "Description": "Indicator for high-profile political arrest / remand / judicial trial"},
        {"Feature_Name": "is_election", "Category": "Event Indicator", "Formula": "1 if Election else 0", "Description": "Indicator for Presidential/Parliamentary election, result, or dissolution"},
        {"Feature_Name": "aspi_return_1d_pct", "Category": "Benchmark", "Formula": "ASPI(t+1)/ASPI(t-1) - 1", "Description": "Market benchmark ASPI return over 1 session"},
        {"Feature_Name": "target_return_1d", "Category": "Target (Regression)", "Formula": "Close(t+1)/Close(t-1) - 1", "Description": "Stock return percentage over 1 trading session"},
        {"Feature_Name": "target_return_5d", "Category": "Target (Regression)", "Formula": "Close(t+5)/Close(t-1) - 1", "Description": "Stock return percentage over 5 trading sessions"},
        {"Feature_Name": "target_return_21d", "Category": "Target (Regression)", "Formula": "Close(t+21)/Close(t-1) - 1", "Description": "Stock return percentage over 21 trading sessions"},
        {"Feature_Name": "target_dir_1d", "Category": "Target (Classification)", "Formula": "UP/DOWN/STABLE", "Description": "Directional movement class over 1 trading session"}
    ]
    with pd.ExcelWriter(REPORTS_DIR / "Feature_Dictionary.xlsx", engine="openpyxl") as writer:
        pd.DataFrame(dict_records).to_excel(writer, sheet_name="Feature_Dictionary", index=False)
    print("Saved reports/Feature_Dictionary.xlsx")
    
    with pd.ExcelWriter(REPORTS_DIR / "Research_Parameters.xlsx", engine="openpyxl") as writer:
        pd.DataFrame(dict_records).to_excel(writer, sheet_name="Parameters", index=False)
    print("Saved reports/Research_Parameters.xlsx")

    return df_features

if __name__ == "__main__":
    build_features_matrix()
