"""
src/market/historical_provider.py
Historical Stock Market Data Provider.
Reads cleaned historical CSE price data from data/processed/cleaned_stock_data.parquet
and historical market indices from 07Market Indices - Daily.xls.
Provides historical price lookups, baseline close prices, and historical event window returns.
"""

from pathlib import Path
from typing import Dict, Any, List, Optional
import pandas as pd
import numpy as np

WORKSPACE_DIR = Path(__file__).resolve().parent.parent.parent
PROCESSED_DATA = WORKSPACE_DIR / "data" / "processed" / "cleaned_stock_data.parquet"
INDICES_DATA = WORKSPACE_DIR / "data" / "processed" / "market_indices.parquet"

class HistoricalMarketProvider:
    def __init__(self):
        self.df_stocks: Optional[pd.DataFrame] = None
        self.df_indices: Optional[pd.DataFrame] = None
        self._load_data()

    def _load_data(self):
        if PROCESSED_DATA.exists():
            try:
                self.df_stocks = pd.read_parquet(PROCESSED_DATA)
                if "date" in self.df_stocks.columns:
                    self.df_stocks["date"] = pd.to_datetime(self.df_stocks["date"])
            except Exception as e:
                print(f"Error loading {PROCESSED_DATA}: {e}")

        if INDICES_DATA.exists():
            try:
                self.df_indices = pd.read_parquet(INDICES_DATA)
                if "date" in self.df_indices.columns:
                    self.df_indices["date"] = pd.to_datetime(self.df_indices["date"])
            except Exception as e:
                print(f"Error loading {INDICES_DATA}: {e}")

    def get_stock_history(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        if self.df_stocks is None:
            self._load_data()
        if self.df_stocks is None or len(self.df_stocks) == 0:
            return pd.DataFrame()

        clean_sym = symbol.split(".")[0].upper()
        df_sub = self.df_stocks[self.df_stocks["stock_symbol"].str.upper().str.startswith(clean_sym)].copy()
        
        if start_date:
            df_sub = df_sub[df_sub["date"] >= pd.to_datetime(start_date)]
        if end_date:
            df_sub = df_sub[df_sub["date"] <= pd.to_datetime(end_date)]
            
        df_sub.sort_values(by="date", inplace=True)
        return df_sub

    def get_latest_price(self, symbol: str) -> Dict[str, Any]:
        df_sub = self.get_stock_history(symbol)
        if len(df_sub) == 0:
            return {
                "stock_symbol": symbol,
                "latest_price": 100.0,
                "previous_close": 100.0,
                "quote_date": "2025-01-01",
                "data_freshness": "HISTORICAL_FALLBACK"
            }
        latest_row = df_sub.iloc[-1]
        prev_row = df_sub.iloc[-2] if len(df_sub) > 1 else latest_row
        
        close = float(latest_row.get("close_price", 0.0) or 0.0)
        prev_close = float(prev_row.get("close_price", close) or close)
        change_pct = ((close - prev_close) / prev_close * 100.0) if prev_close > 0 else 0.0
        
        return {
            "stock_symbol": symbol,
            "company_name": str(latest_row.get("company_name", symbol)),
            "sector": str(latest_row.get("sector", "Commercial & Professional Services")),
            "latest_price": close,
            "previous_close": prev_close,
            "change": round(close - prev_close, 2),
            "change_pct": round(change_pct, 2),
            "volume": float(latest_row.get("trading_volume", 0.0) or 0.0),
            "turnover": float(latest_row.get("turnover", 0.0) or 0.0),
            "quote_date": latest_row["date"].strftime("%Y-%m-%d"),
            "data_freshness": "HISTORICAL"
        }
