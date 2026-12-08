"""
src/event_alignment.py
Aligns historical political events with the CSE trading calendar.
Maps announcement dates to:
- t = 0: Effective event trading session
- t = -1: Last pre-event trading session
- Horizon sessions: t = -21, -5, -1, 0, +1, +5, +21
Outputs:
- data/processed/aligned_events.parquet
"""

from pathlib import Path
from typing import Dict, Any, List, Optional
import pandas as pd
import numpy as np

WORKSPACE_DIR = Path(__file__).resolve().parent.parent
EVENTS_PARQUET = WORKSPACE_DIR / "data" / "processed" / "cleaned_political_events.parquet"
INDICES_PARQUET = WORKSPACE_DIR / "data" / "processed" / "market_indices.parquet"
OUT_ALIGNED = WORKSPACE_DIR / "data" / "processed" / "aligned_events.parquet"

def align_events_with_calendar():
    print("Loading events and trading calendar...")
    df_events = pd.read_parquet(EVENTS_PARQUET)
    df_indices = pd.read_parquet(INDICES_PARQUET)
    
    # Valid trading dates sorted chronologically
    trading_dates = sorted(df_indices["date"].unique())
    trading_dates_dt = [pd.to_datetime(d) for d in trading_dates]
    trading_dates_set = set(trading_dates)
    
    aligned_records = []
    
    for _, ev in df_events.iterrows():
        ev_date = ev["event_date"]
        ev_dt = pd.to_datetime(ev_date)
        
        # Determine t = 0
        if ev_date in trading_dates_set:
            t0_date = ev_date
            t0_idx = trading_dates.index(ev_date)
        else:
            # Find next eligible trading session
            future_dates = [i for i, d in enumerate(trading_dates_dt) if d >= ev_dt]
            if future_dates:
                t0_idx = future_dates[0]
                t0_date = trading_dates[t0_idx]
            else:
                continue
                
        # Determine t = -1, -5, -21, +1, +5, +21
        t_minus_1 = trading_dates[t0_idx - 1] if t0_idx >= 1 else None
        t_minus_5 = trading_dates[t0_idx - 5] if t0_idx >= 5 else None
        t_minus_21 = trading_dates[t0_idx - 21] if t0_idx >= 21 else None
        
        t_plus_1 = trading_dates[t0_idx + 1] if t0_idx + 1 < len(trading_dates) else None
        t_plus_5 = trading_dates[t0_idx + 5] if t0_idx + 5 < len(trading_dates) else None
        t_plus_21 = trading_dates[t0_idx + 21] if t0_idx + 21 < len(trading_dates) else None
        
        rec = dict(ev)
        rec["effective_trading_date_t0"] = t0_date
        rec["t_minus_1"] = t_minus_1
        rec["t_minus_5"] = t_minus_5
        rec["t_minus_21"] = t_minus_21
        rec["t_plus_1"] = t_plus_1
        rec["t_plus_5"] = t_plus_5
        rec["t_plus_21"] = t_plus_21
        rec["trading_session_index"] = t0_idx
        aligned_records.append(rec)
        
    df_aligned = pd.DataFrame(aligned_records)
    OUT_ALIGNED.parent.mkdir(parents=True, exist_ok=True)
    df_aligned.to_parquet(OUT_ALIGNED, index=False)
    print(f"Aligned {len(df_aligned)} political events with CSE trading calendar. Saved to {OUT_ALIGNED}")
    return df_aligned

if __name__ == "__main__":
    align_events_with_calendar()
