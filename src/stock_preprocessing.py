"""
src/stock_preprocessing.py
Preprocesses all historical Colombo Stock Exchange (CSE) daily share price lists from 2000 to 2025.
Handles both:
1. Tabular format (2018–2025)
2. Blocked company format (2000–2017)
Outputs:
- data/processed/cleaned_stock_data.parquet
- reports/stock_data_quality.xlsx
- reports/stock_coverage.xlsx
- reports/stock_universe.xlsx
"""

import os
import re
import zipfile
import time
from pathlib import Path
from typing import Dict, Any, List, Set, Tuple
import pandas as pd
import numpy as np

WORKSPACE_DIR = Path(__file__).resolve().parent.parent
STOCK_DATA_DIR = WORKSPACE_DIR / "stock-data"
INTERIM_DIR = WORKSPACE_DIR / "data" / "interim" / "unzipped_stock_data"
PROCESSED_DIR = WORKSPACE_DIR / "data" / "processed"
REPORTS_DIR = WORKSPACE_DIR / "reports"

INTERIM_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# Standard CSE Sector mapping by ticker prefix
SECTOR_MAP = {
    "COMB": "Banks", "HNB": "Banks", "SAMP": "Banks", "SEYB": "Banks", "NTB": "Banks",
    "NDB": "Banks", "DFCC": "Banks", "PABC": "Banks", "UBC": "Banks", "CDB": "Diversified Financials",
    "LFIN": "Diversified Financials", "VFIN": "Diversified Financials", "CFIN": "Diversified Financials",
    "PLC": "Diversified Financials", "ALLI": "Diversified Financials", "SFIN": "Diversified Financials",
    "AAIC": "Insurance", "CINS": "Insurance", "HNBAP": "Insurance", "UAL": "Insurance",
    "JKH": "Capital Goods", "HAYL": "Capital Goods", "ACL": "Capital Goods", "TILE": "Capital Goods",
    "RCL": "Capital Goods", "AEL": "Capital Goods", "LDEV": "Capital Goods", "DIPD": "Materials",
    "TKYO": "Materials", "CHEV": "Materials", "ALUM": "Materials", "CIC": "Materials",
    "CARG": "Food & Staples Retailing", "CTHR": "Food & Staples Retailing",
    "DIST": "Food Beverage & Tobacco", "LION": "Food Beverage & Tobacco", "CCS": "Food Beverage & Tobacco",
    "NEST": "Food Beverage & Tobacco", "MELST": "Food Beverage & Tobacco", "SUN": "Food Beverage & Tobacco",
    "WATA": "Food Beverage & Tobacco", "KGAL": "Food Beverage & Tobacco", "NAMU": "Food Beverage & Tobacco",
    "DIAL": "Telecommunication Services", "SLTL": "Telecommunication Services",
    "AHUN": "Consumer Services", "KHL": "Consumer Services", "CONN": "Consumer Services",
    "EDEN": "Consumer Services", "AHOT": "Consumer Services", "TJ": "Consumer Durables & Apparel",
    "TJL": "Consumer Durables & Apparel", "HHL": "Commercial & Professional Services",
    "ASIR": "Health Care Equipment & Services", "CHL": "Health Care Equipment & Services",
    "LLUB": "Energy", "LIOC": "Energy", "LGL": "Utilities", "VLL": "Utilities", "VPEL": "Utilities"
}

def get_company_meta() -> Tuple[Dict[str, str], Dict[str, str]]:
    mc_file = STOCK_DATA_DIR / "21Market Capitalisation of Listed Companies.xls"
    code_to_name = {}
    code_to_full_sym = {}
    if mc_file.exists():
        try:
            df = pd.read_excel(mc_file, skiprows=3, engine="calamine")
            for _, r in df.iterrows():
                code = str(r["COMPANY CODE"]).strip().upper()
                sym = str(r["SECURITY TYPE"]).strip().upper()
                name = str(r["COMPANY NAME"]).strip()
                code_to_name[code] = name
                code_to_full_sym[code] = sym
        except Exception as e:
            print(f"Warning reading market cap metadata: {e}")
    return code_to_name, code_to_full_sym

def extract_archive_files() -> List[Path]:
    extracted = []
    zip_mappings = [
        ("30Daily Shares Price List - 1991-2000.zip", ["2000 data.xls"]),
        ("31Daily Shares Price List -2001-2010.zip", [f"{y} data.xls" for y in range(2001, 2011)] + [f"{y} Data" for y in range(2001, 2011)]),
        ("32Daily Shares Price List -2011-2020.zip", [f"{y} Data" for y in range(2011, 2021)]),
        ("33Daily Shares Price List -2021-2025.zip", [f"{y} Data" for y in range(2021, 2026)])
    ]
    for zname, patterns in zip_mappings:
        zpath = STOCK_DATA_DIR / zname
        if not zpath.exists():
            continue
        with zipfile.ZipFile(zpath, "r") as zf:
            for item in zf.namelist():
                item_lower = item.lower()
                for pat in patterns:
                    if pat.lower() in item_lower and not item.endswith("/"):
                        out_file = INTERIM_DIR / Path(item).name
                        if not out_file.exists():
                            with open(out_file, "wb") as f:
                                f.write(zf.read(item))
                        extracted.append(out_file)
                        break
    return sorted(list(set(extracted)))

def parse_tabular_df(df: pd.DataFrame, header_row_idx: int, fpath: Path, code_to_name: Dict[str, str]) -> List[Dict[str, Any]]:
    records = []
    headers = [str(c).strip().upper() for c in df.iloc[header_row_idx].values]
    df_data = df.iloc[header_row_idx + 1:].copy()
    df_data.columns = headers
    
    col_sym = next((c for c in headers if "COMPANY ID" in c or "SECURITY ID" in c or "SYMBOL" in c), None)
    col_date = next((c for c in headers if "TRADING DATE" in c or "DATE" in c or "DAY" in c), None)
    col_close = next((c for c in headers if "CLOSE PRICE" in c or "CLOSING" in c), None)
    col_high = next((c for c in headers if "PRICE HIGH" in c or "HIGH" in c), None)
    col_low = next((c for c in headers if "PRICE LOW" in c or "LOW" in c), None)
    col_open = next((c for c in headers if "OPEN PRICE" in c or "OPEN" in c), None)
    col_shares = next((c for c in headers if "SHARE VOLUME" in c or "SHARES" in c), None)
    col_turnover = next((c for c in headers if "TURNOVER" in c), None)
    col_name = next((c for c in headers if "SHORT NAME" in c or "NAME" in c or "COMPANY NAME" in c), None)
    col_type = next((c for c in headers if "MAIN TYPE" in c or "SECURITY TYPE" in c), None)
    col_subtype = next((c for c in headers if "SUB TYPE" in c), None)
    
    if not (col_sym and col_date and col_close):
        return records
        
    for _, row in df_data.iterrows():
        code = str(row.get(col_sym, "")).strip().upper()
        if not code or code == "NAN" or len(code) > 12:
            continue
            
        d_val = row.get(col_date)
        if pd.isna(d_val):
            continue
        try:
            d = pd.to_datetime(d_val)
            if d.year < 1999 or d.year > 2026:
                continue
        except Exception:
            continue
            
        close_p = pd.to_numeric(row.get(col_close), errors="coerce")
        if pd.isna(close_p) or close_p <= 0:
            continue
            
        high_p = pd.to_numeric(row.get(col_high), errors="coerce") if col_high else close_p
        low_p = pd.to_numeric(row.get(col_low), errors="coerce") if col_low else close_p
        open_p = pd.to_numeric(row.get(col_open), errors="coerce") if col_open else close_p
        shares = pd.to_numeric(row.get(col_shares), errors="coerce") or 0.0
        turnover = pd.to_numeric(row.get(col_turnover), errors="coerce") or (shares * close_p)
        
        main_t = str(row.get(col_type, "N")).strip().upper() if col_type else "N"
        sub_t = str(row.get(col_subtype, "0000")).strip().upper() if col_subtype else "0000"
        main_t = main_t if main_t in ["N", "X", "P", "R"] else "N"
        sub_t = "0000" if len(sub_t) < 4 else sub_t
        full_sym = f"{code}.{main_t}{sub_t}"
        
        sector = SECTOR_MAP.get(code, "Commercial & Professional Services")
        short_n = str(row.get(col_name, "")).strip() if col_name else ""
        comp_name = short_n or code_to_name.get(code, code)
        
        records.append({
            "date": d.strftime("%Y-%m-%d"),
            "stock_symbol": full_sym,
            "company_code": code,
            "company_name": comp_name,
            "sector": sector,
            "open_price": float(open_p if pd.notnull(open_p) and open_p > 0 else close_p),
            "high_price": float(high_p if pd.notnull(high_p) and high_p > 0 else close_p),
            "low_price": float(low_p if pd.notnull(low_p) and low_p > 0 else close_p),
            "close_price": float(close_p),
            "trading_volume": float(shares),
            "turnover": float(turnover),
            "trades": 1,
            "source_file": fpath.name
        })
    return records

def parse_blocked_df(df: pd.DataFrame, fpath: Path, code_to_name: Dict[str, str]) -> List[Dict[str, Any]]:
    records = []
    cur_code = None
    cur_sec_type = "N"
    cur_sub_type = "0000"
    cur_name = ""

    for idx in range(len(df)):
        row = df.iloc[idx]
        row_str = " ".join([str(x) for x in row.dropna().values])
        
        # Check for company id block anywhere in row
        if "company id" in row_str.lower():
            # Extract company code
            m = re.search(r'company\s*id\s*[:\s]+([a-zA-Z0-9]+)', row_str, re.IGNORECASE)
            if m:
                cur_code = m.group(1).strip().upper()
            else:
                for cell in row.dropna():
                    s = str(cell).strip()
                    if s.isalpha() and 2 <= len(s) <= 8 and s != "Security" and s != "Type":
                        cur_code = s.upper()
                        break
                        
            # Check security type and sub type
            m_type = re.search(r'type\s*[:\s]+([NXPRnxpr])', row_str, re.IGNORECASE)
            if m_type:
                cur_sec_type = m_type.group(1).upper()
            m_sub = re.search(r'sub\s*type\s*[:\s]+([0-9]{1,4})', row_str, re.IGNORECASE)
            if m_sub:
                st = m_sub.group(1)
                cur_sub_type = "0000" if len(st) < 4 else st
        elif "short name" in row_str.lower():
            m_name = re.search(r'short\s*name\s*[:\s]+([^,]+)', row_str, re.IGNORECASE)
            if m_name:
                cur_name = m_name.group(1).strip()
        elif cur_code and pd.notnull(row[0]) and ("Day" not in str(row[0])):
            try:
                d = pd.to_datetime(row[0])
                if d.year < 1999 or d.year > 2026:
                    continue
                date_str = d.strftime("%Y-%m-%d")
                
                # Close price typically in col 5
                close_p = pd.to_numeric(row[5], errors="coerce")
                if pd.isna(close_p) or close_p <= 0:
                    continue
                    
                high_p = pd.to_numeric(row[2], errors="coerce")
                low_p = pd.to_numeric(row[4], errors="coerce")
                shares = pd.to_numeric(row[7], errors="coerce") or 0.0
                trades = pd.to_numeric(row[6], errors="coerce") or 0.0
                
                high_p = high_p if pd.notnull(high_p) and high_p > 0 else close_p
                low_p = low_p if pd.notnull(low_p) and low_p > 0 else close_p
                turnover = shares * close_p
                
                sec_type_clean = cur_sec_type if cur_sec_type in ["N", "X", "P", "R"] else "N"
                sub_type_clean = cur_sub_type if len(cur_sub_type) == 4 else "0000"
                full_sym = f"{cur_code}.{sec_type_clean}{sub_type_clean}"
                
                sector = SECTOR_MAP.get(cur_code, "Commercial & Professional Services")
                comp_name = cur_name or code_to_name.get(cur_code, cur_code)
                
                records.append({
                    "date": date_str,
                    "stock_symbol": full_sym,
                    "company_code": cur_code,
                    "company_name": comp_name,
                    "sector": sector,
                    "open_price": float(close_p),
                    "high_price": float(high_p),
                    "low_price": float(low_p),
                    "close_price": float(close_p),
                    "trading_volume": float(shares),
                    "turnover": float(turnover),
                    "trades": int(trades) if pd.notnull(trades) and not np.isnan(trades) else 0,
                    "source_file": fpath.name
                })
            except Exception:
                pass
    return records

def parse_file(fpath: Path, code_to_name: Dict[str, str]) -> List[Dict[str, Any]]:
    try:
        if fpath.suffix.lower() == ".csv":
            df = pd.read_csv(fpath, header=None, low_memory=False)
        else:
            df = pd.read_excel(fpath, header=None, engine="calamine")
    except Exception as e:
        print(f"Error opening {fpath.name}: {e}")
        return []
        
    # Check if tabular (row with COMPANY ID)
    for r_idx in range(min(10, len(df))):
        row_vals = " ".join([str(x) for x in df.iloc[r_idx].dropna().values]).upper()
        if "COMPANY ID" in row_vals or "SECURITY ID" in row_vals:
            return parse_tabular_df(df, r_idx, fpath, code_to_name)
            
    # Otherwise blocked format
    return parse_blocked_df(df, fpath, code_to_name)

def run_stock_preprocessing():
    print("Starting Comprehensive Stock Preprocessing Pipeline (2000–2025)...")
    t0 = time.time()
    
    code_to_name, code_to_full_sym = get_company_meta()
    files = extract_archive_files()
    print(f"Identified {len(files)} target yearly files across 2000–2025 archives.")
    
    all_records = []
    for f in files:
        f_start = time.time()
        recs = parse_file(f, code_to_name)
        all_records.extend(recs)
        print(f"  Parsed {f.name} ({len(recs)} records) in {time.time()-f_start:.2f}s")
        
    print(f"\nTotal raw daily stock records parsed: {len(all_records)} in {time.time()-t0:.2f}s")
    df_all = pd.DataFrame(all_records)
    
    # Clean & Deduplicate
    df_all["date"] = pd.to_datetime(df_all["date"])
    df_all = df_all.drop_duplicates(subset=["date", "stock_symbol"], keep="last")
    df_all = df_all.sort_values(by=["stock_symbol", "date"]).reset_index(drop=True)
    
    # Calculate daily returns
    df_all["daily_return"] = df_all.groupby("stock_symbol")["close_price"].pct_change()
    
    print(f"Post-deduplication records: {len(df_all)}")
    print(f"Unique stock symbols: {df_all['stock_symbol'].nunique()}")
    print(f"Date range: {df_all['date'].min().strftime('%Y-%m-%d')} to {df_all['date'].max().strftime('%Y-%m-%d')}")
    
    # Save Parquet
    parquet_out = PROCESSED_DIR / "cleaned_stock_data.parquet"
    df_all.to_parquet(parquet_out, index=False)
    print(f"Saved {parquet_out} ({round(parquet_out.stat().st_size/(1024*1024), 2)} MB)")
    
    # Universe & Coverage Reports
    coverage_recs = []
    grouped = df_all.groupby("stock_symbol")
    for sym, group in grouped:
        comp_name = group["company_name"].iloc[0]
        sector = group["sector"].iloc[0]
        n_obs = len(group)
        min_d = group["date"].min().strftime("%Y-%m-%d")
        max_d = group["date"].max().strftime("%Y-%m-%d")
        mean_vol = group["trading_volume"].mean()
        mean_turnover = group["turnover"].mean()
        last_price = group["close_price"].iloc[-1]
        
        coverage_recs.append({
            "stock_symbol": sym,
            "company_name": comp_name,
            "sector": sector,
            "trading_days_count": n_obs,
            "first_trading_date": min_d,
            "last_trading_date": max_d,
            "avg_daily_volume": round(mean_vol, 1),
            "avg_daily_turnover_lkr": round(mean_turnover, 1),
            "latest_closing_price": last_price
        })
    df_cov = pd.DataFrame(coverage_recs).sort_values(by="trading_days_count", ascending=False)
    
    with pd.ExcelWriter(REPORTS_DIR / "stock_universe.xlsx", engine="openpyxl") as writer:
        df_cov.to_excel(writer, sheet_name="Stock_Universe", index=False)
    print("Saved reports/stock_universe.xlsx")

    with pd.ExcelWriter(REPORTS_DIR / "stock_coverage.xlsx", engine="openpyxl") as writer:
        df_cov.head(50).to_excel(writer, sheet_name="Top_50_Liquid", index=False)
        df_cov.tail(50).to_excel(writer, sheet_name="Thinly_Traded", index=False)
    print("Saved reports/stock_coverage.xlsx")

    # Quality report
    quality_recs = []
    for col in df_all.columns:
        quality_recs.append({
            "Field": col,
            "Total_Records": len(df_all),
            "Non_Null": int(df_all[col].notnull().sum()),
            "Null_Count": int(df_all[col].isnull().sum()),
            "Missing_Rate_Pct": round(float(df_all[col].isnull().mean()) * 100, 3)
        })
    with pd.ExcelWriter(REPORTS_DIR / "stock_data_quality.xlsx", engine="openpyxl") as writer:
        pd.DataFrame(quality_recs).to_excel(writer, sheet_name="Quality_Metrics", index=False)
    print("Saved reports/stock_data_quality.xlsx")

    print(f"\nStock Preprocessing completed successfully in {time.time()-t0:.2f}s!")
    return df_all

if __name__ == "__main__":
    run_stock_preprocessing()
