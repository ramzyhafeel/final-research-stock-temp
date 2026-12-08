"""
scripts/extract_indices.py
Extracts ASPI, Milanka, S&P SL20, and sector daily indices from stock-data/07Market Indices - Daily.xls.
Outputs:
- data/processed/market_indices.parquet
"""

from pathlib import Path
import pandas as pd
import numpy as np

WORKSPACE_DIR = Path(__file__).resolve().parent.parent
INDICES_XLS = WORKSPACE_DIR / "stock-data" / "07Market Indices - Daily.xls"
OUT_PARQUET = WORKSPACE_DIR / "data" / "processed" / "market_indices.parquet"

def parse_market_indices():
    print(f"Reading {INDICES_XLS} with calamine...")
    df_raw = pd.read_excel(INDICES_XLS, header=None, engine="calamine")
    print(f"Loaded raw indices table: {df_raw.shape}")
    
    # Row 3 and 4 have index names. Data starts at row 5.
    # Col 0 is Date.
    # Col 1 is All Share Price Index (ASPI).
    # Col 2 is Milanka Price Index.
    # Col 3 is S&P Sri Lanka 20 (or sub-indices).
    
    records = []
    for idx in range(5, len(df_raw)):
        row = df_raw.iloc[idx]
        d_val = row[0]
        if pd.isna(d_val):
            continue
        try:
            d = pd.to_datetime(d_val)
        except Exception:
            continue
            
        aspi = pd.to_numeric(row[1], errors="coerce")
        milanka = pd.to_numeric(row[2], errors="coerce") if len(row) > 2 else np.nan
        sp20 = pd.to_numeric(row[3], errors="coerce") if len(row) > 3 else np.nan
        
        # Ensure reasonable ASPI
        if pd.notnull(aspi) and aspi > 0:
            records.append({
                "date": d.strftime("%Y-%m-%d"),
                "aspi": float(aspi),
                "milanka": float(milanka) if pd.notnull(milanka) else None,
                "sp_sl20": float(sp20) if pd.notnull(sp20) else None
            })
            
    df_indices = pd.DataFrame(records)
    df_indices.drop_duplicates(subset=["date"], inplace=True)
    df_indices.sort_values(by="date", inplace=True)
    df_indices.reset_index(drop=True, inplace=True)
    
    # Calculate daily returns
    df_indices["aspi_return"] = df_indices["aspi"].pct_change()
    
    print(f"Extracted {len(df_indices)} daily index records from {df_indices['date'].min()} to {df_indices['date'].max()}.")
    OUT_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    df_indices.to_parquet(OUT_PARQUET, index=False)
    print(f"Saved {OUT_PARQUET}")
    return df_indices

if __name__ == "__main__":
    parse_market_indices()
