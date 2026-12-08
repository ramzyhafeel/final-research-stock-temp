"""Comprehensive CSE stock preprocessing (2000-2025) across all sheets, formats, and share splits."""

from __future__ import annotations
import re
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from src.v2.config_loader import RAW_STOCK_DIR, DATA_V2_DIR, REPORTS_DIR, GATES_DIR
from src.v2.calendar_and_indices import build_trading_calendar_and_indices
from src.v2.corporate_actions import parse_share_splits

# Curated CSE GICS Sector Map (expanded from CSE 2020-2025 GICS classification)
GICS_SECTOR_MAP: Dict[str, str] = {
    # Banks
    "COMB": "Banks", "HNB": "Banks", "SAMP": "Banks", "SEYB": "Banks", "NTB": "Banks",
    "NDB": "Banks", "DFCC": "Banks", "PABC": "Banks", "UBC": "Banks", "ABL": "Banks",
    "CBNK": "Banks", "HDFC": "Banks", "SDB": "Banks", "MBSL": "Diversified Financials",
    # Diversified Financials
    "CDB": "Diversified Financials", "LFIN": "Diversified Financials", "VFIN": "Diversified Financials",
    "CFIN": "Diversified Financials", "PLC": "Diversified Financials", "ALLI": "Diversified Financials",
    "SFIN": "Diversified Financials", "LOFC": "Diversified Financials", "LOLC": "Diversified Financials",
    "BIL": "Diversified Financials", "AAF": "Diversified Financials", "FCT": "Diversified Financials",
    "CALT": "Diversified Financials", "COCR": "Diversified Financials", "PLC": "Diversified Financials",
    "AMF": "Diversified Financials", "BFL": "Food Beverage & Tobacco", "GUAR": "Diversified Financials",
    "CINV": "Diversified Financials", "CTLC": "Diversified Financials", "MERC": "Diversified Financials",
    "SFCL": "Diversified Financials", "HNBF": "Diversified Financials", "UBF": "Diversified Financials",
    "SINH": "Diversified Financials", "VONE": "Diversified Financials", "CFI": "Diversified Financials",
    # Insurance
    "AAIC": "Insurance", "CINS": "Insurance", "HASU": "Insurance", "UAL": "Insurance",
    "JINS": "Insurance", "ALHP": "Insurance", "COOP": "Insurance", "PINS": "Insurance",
    "APLA": "Insurance", "SINS": "Insurance",
    # Capital Goods
    "JKH": "Capital Goods", "HAYL": "Capital Goods", "ACL": "Capital Goods", "TILE": "Capital Goods",
    "RCL": "Capital Goods", "AEL": "Capital Goods", "LDEV": "Capital Goods", "HHL": "Capital Goods",
    "SPEN": "Capital Goods", "CIND": "Capital Goods", "LWL": "Capital Goods", "KCAB": "Capital Goods",
    "RICH": "Capital Goods", "BRWN": "Capital Goods", "SHL": "Capital Goods", "LCEY": "Capital Goods",
    "CERA": "Capital Goods", "ASHO": "Capital Goods", "EBCR": "Capital Goods", "DOCK": "Capital Goods",
    "COLS": "Capital Goods", "SIER": "Capital Goods",
    # Materials
    "DIPD": "Materials", "TKYO": "Materials", "CHEV": "Materials", "ALUM": "Materials",
    "CIC": "Materials", "HAYC": "Materials", "PARQ": "Materials", "GLAS": "Materials",
    "REXP": "Materials", "LLUB": "Energy", "LIOC": "Energy", "LGL": "Utilities",
    "VPEL": "Utilities", "VLL": "Utilities", "PAP": "Utilities", "HPWR": "Utilities",
    "LVLT": "Utilities", "WIND": "Utilities",
    # Food Beverage & Tobacco & Staples Retailing
    "DIST": "Food Beverage & Tobacco", "LION": "Food Beverage & Tobacco", "CCS": "Food Beverage & Tobacco",
    "NEST": "Food Beverage & Tobacco", "MELS": "Food Beverage & Tobacco", "MELST": "Food Beverage & Tobacco",
    "SUN": "Food Beverage & Tobacco", "WATA": "Food Beverage & Tobacco", "KGAL": "Food Beverage & Tobacco",
    "NAMU": "Food Beverage & Tobacco", "CTC": "Food Beverage & Tobacco", "BREW": "Food Beverage & Tobacco",
    "GRAN": "Food Beverage & Tobacco", "TAFL": "Food Beverage & Tobacco", "LMF": "Food Beverage & Tobacco",
    "COCO": "Food Beverage & Tobacco", "KFP": "Food Beverage & Tobacco", "AGPL": "Food Beverage & Tobacco",
    "HOPL": "Food Beverage & Tobacco", "KVAL": "Food Beverage & Tobacco", "BALA": "Food Beverage & Tobacco",
    "MASK": "Food Beverage & Tobacco", "MAL": "Food Beverage & Tobacco", "TPL": "Food Beverage & Tobacco",
    "CARG": "Food & Staples Retailing", "CTHR": "Food & Staples Retailing", "ODEL": "Retailing",
    "SINS": "Retailing", "ABAN": "Retailing", "CLPL": "Real Estate", "OSEA": "Real Estate",
    "CTLD": "Real Estate", "YORK": "Real Estate", "ASCO": "Real Estate",
    # Telecom, Healthcare, Consumer Services, Apparel
    "DIAL": "Telecommunication Services", "SLTL": "Telecommunication Services",
    "AHUN": "Consumer Services", "KHL": "Consumer Services", "CONN": "Consumer Services",
    "EDEN": "Consumer Services", "AHOT": "Consumer Services", "AHPL": "Consumer Services",
    "GHLL": "Consumer Services", "RHTL": "Consumer Services", "SERV": "Consumer Services",
    "TAJ": "Consumer Services", "TJL": "Consumer Durables & Apparel", "MGT": "Consumer Durables & Apparel",
    "HEXP": "Consumer Durables & Apparel", "HELA": "Consumer Durables & Apparel",
    "ASIR": "Health Care Equipment & Services", "CHL": "Health Care Equipment & Services",
    "LHCL": "Health Care Equipment & Services", "NHL": "Health Care Equipment & Services",
    "PKME": "Transportation", "EXPO": "Transportation",
    "TYRE": "Automobiles & Components",
}


def _to_num(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    s = series.astype(str).str.replace(",", "", regex=False).str.strip()
    s = s.replace({"": np.nan, "nan": np.nan, "None": np.nan, "-": np.nan})
    return pd.to_numeric(s, errors="coerce")


def load_company_metadata() -> Dict[str, str]:
    """Load company_code -> company_name from 21Market Capitalisation of Listed Companies.xls."""
    mc_file = RAW_STOCK_DIR / "21Market Capitalisation of Listed Companies.xls"
    code_to_name: Dict[str, str] = {}
    if not mc_file.exists():
        return code_to_name
    xl = pd.ExcelFile(mc_file, engine="calamine")
    for sh in sorted(xl.sheet_names):
        try:
            df = pd.read_excel(xl, sheet_name=sh, header=None)
            hdr_idx = None
            for r in range(min(8, len(df))):
                txt = " ".join(str(x) for x in df.iloc[r].values if pd.notna(x)).upper()
                if "COMPANY CODE" in txt and "COMPANY NAME" in txt:
                    hdr_idx = r
                    break
            if hdr_idx is None:
                continue
            hdr = [str(c).strip().upper() for c in df.iloc[hdr_idx].values]
            sub = df.iloc[hdr_idx + 1:].copy()
            sub.columns = hdr
            c_code = next((c for c in hdr if "COMPANY CODE" in c), None)
            c_name = next((c for c in hdr if "COMPANY NAME" in c), None)
            if not (c_code and c_name):
                continue
            for _, row in sub.iterrows():
                code = str(row[c_code]).strip().upper()
                name = str(row[c_name]).strip()
                if code and code != "NAN" and name and name.upper() != "NAN":
                    code_to_name[code] = name
        except Exception:
            continue
    return code_to_name


def _parse_3col_2000(df: pd.DataFrame, fname: str) -> pd.DataFrame:
    """Parse 2000 data.xls (Date, CompanyCode, ClosePrice)."""
    sub = df.iloc[:, :3].copy()
    sub.columns = ["date_raw", "code_raw", "close_raw"]
    sub["date"] = pd.to_datetime(sub["date_raw"], errors="coerce")
    sub["close_price"] = _to_num(sub["close_raw"])
    sub["company_code"] = sub["code_raw"].astype(str).str.strip().str.upper()
    sub = sub[
        sub["date"].notna()
        & (sub["date"].dt.year == 2000)
        & sub["close_price"].notna()
        & (sub["close_price"] > 0)
        & sub["company_code"].str.match(r"^[A-Z0-9]{2,8}$", na=False)
    ].copy()
    sub["sec_type"] = "N"
    sub["sub_type"] = "0000"
    sub["stock_symbol"] = sub["company_code"] + ".N0000"
    sub["short_name"] = sub["company_code"]
    sub["open_price"] = sub["close_price"]
    sub["high_price"] = sub["close_price"]
    sub["low_price"] = sub["close_price"]
    sub["trading_volume"] = np.nan
    sub["turnover"] = np.nan
    sub["trades"] = np.nan
    sub["source_file"] = fname
    return sub[["date", "stock_symbol", "company_code", "sec_type", "sub_type", "short_name",
                "open_price", "high_price", "low_price", "close_price", "trading_volume", "turnover", "trades", "source_file"]]


def _parse_2001_dual(df: pd.DataFrame, fname: str) -> pd.DataFrame:
    """Parse 2001 data.xls dual-column layout (cols 0..3 and cols 10..12)."""
    parts = []
    # Left block: cols 0..3
    if df.shape[1] >= 4:
        left = df.iloc[:, :4].copy()
        left.columns = ["date_raw", "sym_raw", "close_raw", "vol_raw"]
        left["date"] = pd.to_datetime(left["date_raw"], errors="coerce")
        left["close_price"] = _to_num(left["close_raw"])
        left["trading_volume"] = _to_num(left["vol_raw"]).fillna(0.0)
        parts.append(left)
    # Right block: cols 10..12
    if df.shape[1] >= 13:
        right = df.iloc[:, 10:13].copy()
        right.columns = ["date_raw", "sym_raw", "close_raw"]
        right["date"] = pd.to_datetime(right["date_raw"], errors="coerce")
        right["close_price"] = _to_num(right["close_raw"])
        right["trading_volume"] = np.nan
        parts.append(right)

    combined = pd.concat(parts, ignore_index=True)
    combined = combined[combined["date"].notna() & (combined["date"].dt.year.isin([2001, 2002])) & combined["close_price"].notna() & (combined["close_price"] > 0)].copy()

    # Normalize truncated 10-char symbols like "COMB-N-000" -> ("COMB", "N", "0000")
    parsed_codes, parsed_types, parsed_subs = [], [], []
    for s in combined["sym_raw"].astype(str).str.strip().str.upper():
        m = re.match(r"^([A-Z0-9]+)-([NXPRD])-(\d+)$", s)
        if m:
            parsed_codes.append(m.group(1))
            parsed_types.append(m.group(2))
            sub_t = m.group(3)
            parsed_subs.append("0000" if len(sub_t) < 4 else sub_t[:4])
        else:
            parsed_codes.append(None)
            parsed_types.append(None)
            parsed_subs.append(None)

    combined["company_code"] = parsed_codes
    combined["sec_type"] = parsed_types
    combined["sub_type"] = parsed_subs
    combined = combined[combined["company_code"].notna()].copy()
    combined["stock_symbol"] = combined["company_code"] + "." + combined["sec_type"] + combined["sub_type"]
    combined["short_name"] = combined["company_code"]
    combined["open_price"] = combined["close_price"]
    combined["high_price"] = combined["close_price"]
    combined["low_price"] = combined["close_price"]
    combined["turnover"] = combined["trading_volume"] * combined["close_price"]
    combined["trades"] = np.nan
    combined["source_file"] = fname
    return combined[["date", "stock_symbol", "company_code", "sec_type", "sub_type", "short_name",
                     "open_price", "high_price", "low_price", "close_price", "trading_volume", "turnover", "trades", "source_file"]]


def _repair_2023_shifted_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Repair 2023 Data.csv rows where unquoted >=1000 prices split on comma, shifting columns right."""
    if df.shape[1] <= 12:
        return df
    from itertools import combinations

    def decode_4_prices(tokens: List[float], vwap: float) -> Optional[Tuple[float, float, float, float]]:
        n = len(tokens)
        k = n - 4
        if k <= 0 or k > 4:
            return None
        best = None
        best_score = 1e18
        for comb in combinations(range(n - 1), k):
            if any(comb[j + 1] - comb[j] <= 1 for j in range(len(comb) - 1)):
                continue
            merged: List[float] = []
            idx = 0
            comb_set = set(comb)
            valid = True
            while idx < n:
                if idx in comb_set:
                    a, b = tokens[idx], tokens[idx + 1]
                    if abs(a - round(a)) > 1e-6 or a < 1 or a > 20 or b < 0 or b >= 1000:
                        valid = False
                        break
                    merged.append(round(a) * 1000.0 + b)
                    idx += 2
                else:
                    merged.append(tokens[idx])
                    idx += 1
            if not valid or len(merged) != 4:
                continue
            hi, lo, cl, op = merged
            if lo <= 0 or hi < lo or cl <= 0:
                continue
            spread = (hi - lo) / max(cl, 1.0)
            vwap_err = abs(cl - vwap) / max(vwap, 1.0) if pd.notna(vwap) and vwap > 0 else 0.0
            out_range_pen = (0.0 if lo <= cl <= hi else 0.5) + (0.0 if lo <= op <= hi else 0.5)
            score = vwap_err * 2.0 + spread + out_range_pen
            if score < best_score:
                best_score = score
                best = (hi, lo, cl, op)
        return best

    df = df.iloc[:, :16].copy()
    for c in range(5, 12):
        df[c] = df[c].astype(object)
    shifted_mask = df.iloc[:, 12].notna()
    for r_idx in df.index[shifted_mask]:
        if r_idx <= 3:
            continue
        vals = [df.at[r_idx, c] for c in range(5, min(16, df.shape[1])) if pd.notna(df.at[r_idx, c])]
        if len(vals) < 8:
            continue
        try:
            p_toks = [float(str(x).replace(",", "")) for x in vals[:-3]]
            tr, sh, to = [float(str(x).replace(",", "")) for x in vals[-3:]]
        except Exception:
            continue
        vwap = to / sh if sh > 0 else np.nan
        decoded = decode_4_prices(p_toks, vwap)
        if decoded is not None:
            hi, lo, cl, op = decoded
            df.at[r_idx, 5] = hi
            df.at[r_idx, 6] = lo
            df.at[r_idx, 7] = cl
            df.at[r_idx, 8] = op
            df.at[r_idx, 9] = tr
            df.at[r_idx, 10] = sh
            df.at[r_idx, 11] = to
    return df.iloc[:, :12].copy()


def _parse_tabular(df: pd.DataFrame, hdr_idx: int, fname: str) -> pd.DataFrame:
    """Parse tabular 2016-2025 sheets cleanly with vectorized operations."""
    if fname.lower().endswith(".csv") and df.shape[1] > 12:
        df = _repair_2023_shifted_rows(df)
    hdr = [str(c).strip().upper() for c in df.iloc[hdr_idx].values]
    sub = df.iloc[hdr_idx + 1:].copy()
    sub.columns = hdr

    col_sym = next((c for c in hdr if "COMPANY ID" in c or "SECURITY ID" in c), None)
    col_date = next((c for c in hdr if "TRADING DATE" in c or c == "DATE"), None)
    col_close = next((c for c in hdr if "CLOSE PRICE" in c or "CLOSING" in c), None)
    col_high = next((c for c in hdr if "PRICE HIGH" in c or c == "HIGH"), None)
    col_low = next((c for c in hdr if "PRICE LOW" in c or c == "LOW"), None)
    col_open = next((c for c in hdr if "OPEN PRICE" in c or c == "OPEN"), None)
    col_shares = next((c for c in hdr if "SHARE VOLUME" in c or "SHARES" in c), None)
    col_trades = next((c for c in hdr if "TRADE VOLUME" in c or "TRADES" in c), None)
    col_turnover = next((c for c in hdr if "TURNOVER" in c), None)
    col_name = next((c for c in hdr if "SHORT NAME" in c or "COMPANY NAME" in c), None)
    col_type = next((c for c in hdr if "MAIN TYPE" in c or "SECURITY TYPE" in c), None)
    col_sub = next((c for c in hdr if "SUB TYPE" in c), None)

    if not (col_sym and col_date and col_close):
        return pd.DataFrame()

    out = pd.DataFrame()
    out["company_code"] = sub[col_sym].astype(str).str.strip().str.upper()
    out["date"] = pd.to_datetime(sub[col_date], errors="coerce")
    out["close_price"] = _to_num(sub[col_close])
    out["high_price"] = _to_num(sub[col_high]) if col_high else out["close_price"]
    out["low_price"] = _to_num(sub[col_low]) if col_low else out["close_price"]
    out["open_price"] = _to_num(sub[col_open]) if col_open else out["close_price"]
    out["trading_volume"] = _to_num(sub[col_shares]).fillna(0.0) if col_shares else 0.0
    out["trades"] = _to_num(sub[col_trades]).fillna(0.0) if col_trades else 0.0
    out["turnover"] = _to_num(sub[col_turnover]) if col_turnover else np.nan
    out["short_name"] = sub[col_name].astype(str).str.strip() if col_name else out["company_code"]

    if col_type:
        st = sub[col_type].fillna("").astype(str).str.strip().str.upper()
        out["sec_type"] = st
    else:
        out["sec_type"] = "N"

    if col_sub:
        sbt = sub[col_sub].fillna("").astype(str).str.strip().str.replace(r"\.0$", "", regex=True).str.upper()
        out["sub_type"] = sbt.map(
            lambda v: (lambda x: x.zfill(4) if x.isdigit() and len(x) <= 4 else ("0000" if x in ["", "NAN", "NONE"] else x[:4]))(str(v))
        )
    else:
        out["sub_type"] = "0000"

    valid = (
        out["date"].notna()
        & (out["date"].dt.year >= 2000) & (out["date"].dt.year <= 2025)
        & out["close_price"].notna() & (out["close_price"] > 0)
        & out["company_code"].str.match(r"^[A-Z0-9]{2,10}$", na=False)
    )
    out = out[valid].copy()
    out["high_price"] = out["high_price"].where(out["high_price"] > 0, out["close_price"])
    out["low_price"] = out["low_price"].where(out["low_price"] > 0, out["close_price"])
    out["open_price"] = out["open_price"].where(out["open_price"] > 0, out["close_price"])
    out["turnover"] = out["turnover"].fillna(out["trading_volume"] * out["close_price"])
    out["stock_symbol"] = out["company_code"] + "." + out["sec_type"] + out["sub_type"]
    out["source_file"] = fname
    return out[["date", "stock_symbol", "company_code", "sec_type", "sub_type", "short_name",
                "open_price", "high_price", "low_price", "close_price", "trading_volume", "turnover", "trades", "source_file"]]


def _parse_blocked(df: pd.DataFrame, fname: str) -> pd.DataFrame:
    """Parse blocked 2002-2015 format, including lookahead for 2009 initial AAIC block."""
    # Look ahead to find the very first Company Id header in case rows precede it (e.g. 2009 Data.xls)
    first_code, first_type, first_sub, first_name = None, "N", "0000", ""
    for i in range(min(120, len(df))):
        row_str = " ".join(str(x) for x in df.iloc[i].values if pd.notna(x))
        if "company id" in row_str.lower():
            m = re.search(r"company\s*id\s*[:\s]+([a-zA-Z0-9]+)", row_str, re.IGNORECASE)
            if m:
                first_code = m.group(1).strip().upper()
            m_t = re.search(r"type\s*[:\s]+([NXPRDn xprd])", row_str, re.IGNORECASE)
            if m_t:
                first_type = m_t.group(1).strip().upper()
            m_s = re.search(r"sub\s*t\s*ype\s*[:\s]+([0-9]{1,4})", row_str, re.IGNORECASE)
            if m_s:
                first_sub = m_s.group(1).zfill(4)
            # Check short name near i+1..i+3
            for k in range(i + 1, min(i + 4, len(df))):
                rs2 = " ".join(str(x) for x in df.iloc[k].values if pd.notna(x))
                if "short name" in rs2.lower():
                    mn = re.search(r"short\s*name\s*[:\s]+(.+)", rs2, re.IGNORECASE)
                    if mn:
                        first_name = mn.group(1).strip()
                    break
            break

    # Only use lookahead if 2009 has data rows before the first Company Id header
    cur_code = first_code if "2009" in fname else None
    cur_type = first_type if "2009" in fname else "N"
    cur_sub = first_sub if "2009" in fname else "0000"
    cur_name = first_name if "2009" in fname else ""

    records: List[Dict[str, Any]] = []
    values = df.values
    n_rows, n_cols = values.shape

    for idx in range(n_rows):
        row = values[idx]
        c0 = row[0]
        if c0 is None or (isinstance(c0, float) and np.isnan(c0)):
            # Still check if row contains Company Id / Short Name in later cols
            row_vals = [str(x) for x in row if x is not None and not (isinstance(x, float) and np.isnan(x))]
            if not row_vals:
                continue
            row_str = " ".join(row_vals)
        else:
            # Fast check: is c0 already a datetime/date?
            if hasattr(c0, "year") or (isinstance(c0, str) and len(c0) >= 8 and c0[:4].isdigit() and c0[4] == "-"):
                if cur_code is None:
                    continue
                try:
                    dt = pd.to_datetime(c0)
                    if dt.year < 2000 or dt.year > 2025:
                        continue
                    close_v = row[5] if n_cols > 5 else None
                    close_p = float(str(close_v).replace(",", "")) if close_v is not None and str(close_v).strip() not in ("", "nan", "None") else np.nan
                    if np.isnan(close_p) or close_p <= 0:
                        continue
                    high_v = row[2] if n_cols > 2 else close_p
                    low_v = row[4] if n_cols > 4 else close_p
                    trades_v = row[6] if n_cols > 6 else 0.0
                    shares_v = row[7] if n_cols > 7 else 0.0
                    turn_v = row[8] if n_cols > 8 else np.nan

                    def _flt(v, default):
                        if v is None or (isinstance(v, float) and np.isnan(v)):
                            return default
                        try:
                            x = float(str(v).replace(",", ""))
                            return default if np.isnan(x) else x
                        except Exception:
                            return default

                    high_p = _flt(high_v, close_p)
                    low_p = _flt(low_v, close_p)
                    if high_p <= 0: high_p = close_p
                    if low_p <= 0: low_p = close_p
                    trades_n = _flt(trades_v, 0.0)
                    shares_n = _flt(shares_v, 0.0)
                    turn_n = _flt(turn_v, shares_n * close_p)

                    records.append({
                        "date": dt.normalize(),
                        "stock_symbol": f"{cur_code}.{cur_type}{cur_sub}",
                        "company_code": cur_code,
                        "sec_type": cur_type,
                        "sub_type": cur_sub,
                        "short_name": cur_name or cur_code,
                        "open_price": close_p,
                        "high_price": high_p,
                        "low_price": low_p,
                        "close_price": close_p,
                        "trading_volume": shares_n,
                        "turnover": turn_n,
                        "trades": trades_n,
                        "source_file": fname,
                    })
                    continue
                except Exception:
                    pass
            row_vals = [str(x) for x in row if x is not None and not (isinstance(x, float) and np.isnan(x))]
            row_str = " ".join(row_vals)

        low_str = row_str.lower()
        if "company id" in low_str:
            m = re.search(r"company\s*id\s*[:\s]+([a-zA-Z0-9]+)", row_str, re.IGNORECASE)
            if m:
                cur_code = m.group(1).strip().upper()
                cur_type = "N"
                cur_sub = "0000"
                cur_name = ""
            m_t = re.search(r"type\s*[:\s]+([NXPRDn xprd])", row_str, re.IGNORECASE)
            if m_t:
                cur_type = m_t.group(1).strip().upper()
            m_s = re.search(r"sub\s*t\s*ype\s*[:\s]+([0-9]{1,4})", row_str, re.IGNORECASE)
            if m_s:
                cur_sub = m_s.group(1).zfill(4)
        elif "short name" in low_str:
            m_n = re.search(r"short\s*name\s*[:\s]+(.+)", row_str, re.IGNORECASE)
            if m_n:
                cur_name = re.sub(r"\s+", " ", m_n.group(1)).strip()

    return pd.DataFrame(records)


def apply_split_adjustments(df_stocks: pd.DataFrame, df_splits: pd.DataFrame) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
    """Backward-adjust prices and volumes for documented share splits (05Sub Division)."""
    df = df_stocks.copy()
    df["adj_factor"] = 1.0
    applied_log: List[Dict[str, Any]] = []

    if df_splits.empty:
        for c in ["open_price", "high_price", "low_price", "close_price"]:
            df[f"adj_{c.replace('_price', '')}"] = df[c]
        df["adj_volume"] = df["trading_volume"]
        return df, applied_log

    # Index splits by company_code
    valid_codes = set(df["company_code"].unique())
    for _, sp in df_splits.iterrows():
        code = sp["company_code"]
        if code not in valid_codes:
            continue
        eff_dt = pd.Timestamp(sp["effective_date"])
        mult = float(sp["price_multiplier"])
        st = sp["sec_type"]

        mask_sym = (df["company_code"] == code) & (df["date"] < eff_dt)
        if st in ["N", "X"]:
            mask_sym = mask_sym & (df["sec_type"] == st)

        n_rows = int(mask_sym.sum())
        if n_rows > 0:
            # Verify whether an actual price drop occurred around eff_dt (or if already adjusted)
            sym_after = df[(df["company_code"] == code) & (df["date"] >= eff_dt) & ((df["sec_type"] == st) if st in ["N", "X"] else True)].sort_values("date")
            sym_before = df[mask_sym].sort_values("date")
            pre_px = float(sym_before["close_price"].iloc[-1])
            post_px = float(sym_after["close_price"].iloc[0]) if not sym_after.empty else np.nan
            obs_ratio = post_px / pre_px if (pd.notna(post_px) and pre_px > 0) else np.nan

            # Only apply if raw data actually reflects the split jump (obs_ratio closer to mult than to 1.0)
            # or if mult <= 0.95 and obs_ratio < (1 + mult) / 2
            should_apply = True
            if pd.notna(obs_ratio) and mult < 0.95:
                if abs(obs_ratio - 1.0) < abs(obs_ratio - mult):
                    should_apply = False

            if should_apply:
                df.loc[mask_sym, "adj_factor"] *= mult
                applied_log.append({
                    "company_code": code,
                    "sec_type": st,
                    "effective_date": str(eff_dt.date()),
                    "ratio": f"{sp['old_proportion']}:{sp['new_proportion']}",
                    "multiplier": round(mult, 6),
                    "pre_close": round(pre_px, 2),
                    "post_close": round(post_px, 2) if pd.notna(post_px) else None,
                    "observed_ratio": round(obs_ratio, 4) if pd.notna(obs_ratio) else None,
                    "rows_adjusted": n_rows,
                    "status": "APPLIED",
                })
            else:
                applied_log.append({
                    "company_code": code,
                    "sec_type": st,
                    "effective_date": str(eff_dt.date()),
                    "ratio": f"{sp['old_proportion']}:{sp['new_proportion']}",
                    "multiplier": round(mult, 6),
                    "pre_close": round(pre_px, 2),
                    "post_close": round(post_px, 2) if pd.notna(post_px) else None,
                    "observed_ratio": round(obs_ratio, 4) if pd.notna(obs_ratio) else None,
                    "rows_adjusted": 0,
                    "status": "SKIPPED_NO_RAW_DROP",
                })

    df["adj_open"] = df["open_price"] * df["adj_factor"]
    df["adj_high"] = df["high_price"] * df["adj_factor"]
    df["adj_low"] = df["low_price"] * df["adj_factor"]
    df["adj_close"] = df["close_price"] * df["adj_factor"]
    df["adj_volume"] = df["trading_volume"] / df["adj_factor"]
    return df, applied_log


def run_phase2_cleaning() -> Dict[str, Any]:
    t0 = time.time()
    print("Phase 2.1: Building CSE Trading Calendar & Market Indices (1985-2025)...")
    cal_summary = build_trading_calendar_and_indices()
    df_cal = pd.read_parquet(DATA_V2_DIR / "trading_calendar.parquet")
    cal_date_to_idx = dict(zip(df_cal["date"], df_cal["session_idx_2000"]))

    print("Phase 2.2: Parsing Corporate Actions (Share Splits)...")
    df_splits = parse_share_splits()

    print("Phase 2.3: Parsing All 2000-2025 Daily Stock Archives (All Sheets & Layouts)...")
    code_to_name = load_company_metadata()

    zip_files = [
        ("30Daily Shares Price List - 1991-2000.zip", ["2000 data.xls"]),
        ("31Daily Shares Price List -2001-2010.zip", None),
        ("32Daily Shares Price List -2011-2020.zip", None),
        ("33Daily Shares Price List -2021-2025.zip", None),
    ]

    all_dfs: List[pd.DataFrame] = []
    file_stats: List[Dict[str, Any]] = []

    for zname, allow_list in zip_files:
        zp = RAW_STOCK_DIR / zname
        with zipfile.ZipFile(zp, "r") as zf:
            for item in sorted(zf.namelist()):
                if item.endswith("/"):
                    continue
                fname = Path(item).name
                if allow_list is not None and fname not in allow_list:
                    continue
                t_f = time.time()
                with zf.open(item) as f:
                    if fname.lower().endswith(".csv"):
                        sheets = [("CSV", pd.read_csv(f, header=None, low_memory=False))]
                    else:
                        xl = pd.ExcelFile(f, engine="calamine")
                        sheets = [(sh, pd.read_excel(xl, sheet_name=sh, header=None)) for sh in xl.sheet_names]

                file_parts = []
                for sh_name, df_raw in sheets:
                    if df_raw.empty:
                        continue
                    if fname.startswith("2000 "):
                        part = _parse_3col_2000(df_raw, fname)
                    elif fname.startswith("2001 "):
                        part = _parse_2001_dual(df_raw, fname)
                    else:
                        hdr_idx = None
                        for r in range(min(10, len(df_raw))):
                            txt = " ".join(str(x) for x in df_raw.iloc[r].values if pd.notna(x)).upper()
                            if ("COMPANY ID" in txt or "SECURITY ID" in txt) and ("TRADING DATE" in txt or "CLOSE PRICE" in txt or "CLOSING" in txt):
                                hdr_idx = r
                                break
                        if hdr_idx is not None:
                            part = _parse_tabular(df_raw, hdr_idx, fname)
                        else:
                            part = _parse_blocked(df_raw, fname)
                    if not part.empty:
                        file_parts.append(part)

                df_file = pd.concat(file_parts, ignore_index=True) if file_parts else pd.DataFrame()
                all_dfs.append(df_file)
                file_stats.append({
                    "file": fname,
                    "sheets_parsed": len(file_parts),
                    "records": int(len(df_file)),
                    "seconds": round(time.time() - t_f, 2),
                })
                print(f"  {fname:20s}: {len(df_file):7d} rows ({len(file_parts)} sheets) in {time.time() - t_f:.2f}s")

    df_raw_all = pd.concat([d for d in all_dfs if not d.empty], ignore_index=True)
    raw_total = len(df_raw_all)

    # Keep only ordinary voting (N) and non-voting (X) equities (sub_type 0000)
    sec_counts = df_raw_all["sec_type"].value_counts().to_dict()
    df_eq = df_raw_all[df_raw_all["sec_type"].isin(["N", "X"]) & (df_raw_all["sub_type"] == "0000")].copy()
    non_equity_dropped = raw_total - len(df_eq)

    # Deduplicate (date, stock_symbol)
    before_dedup = len(df_eq)
    df_eq = df_eq.drop_duplicates(subset=["date", "stock_symbol"], keep="last").sort_values(["stock_symbol", "date"]).reset_index(drop=True)
    dups_dropped = before_dedup - len(df_eq)

    # Map company name & GICS sector (explicitly "Unclassified" when unknown)
    df_eq["company_name"] = df_eq["company_code"].map(code_to_name).fillna(df_eq["short_name"])
    df_eq["sector"] = df_eq["company_code"].map(GICS_SECTOR_MAP).fillna("Unclassified")

    # Align to CSE trading calendar session index
    df_eq["session_idx_2000"] = df_eq["date"].map(cal_date_to_idx)
    unmatched_cal = int(df_eq["session_idx_2000"].isna().sum())
    df_eq = df_eq[df_eq["session_idx_2000"].notna()].copy()
    df_eq["session_idx_2000"] = df_eq["session_idx_2000"].astype(int)

    # Apply corporate action (share split) backward adjustment
    print("Phase 2.4: Applying Backward Share-Split Adjustments...")
    df_eq, split_log = apply_split_adjustments(df_eq, df_splits)

    # Compute split-adjusted returns & consecutive-session gaps
    df_eq = df_eq.sort_values(["stock_symbol", "date"]).reset_index(drop=True)
    df_eq["prev_adj_close"] = df_eq.groupby("stock_symbol")["adj_close"].shift(1)
    df_eq["sessions_since_prev_trade"] = df_eq.groupby("stock_symbol")["session_idx_2000"].diff()
    df_eq["log_return"] = np.log(df_eq["adj_close"] / df_eq["prev_adj_close"])
    df_eq["simple_return"] = (df_eq["adj_close"] / df_eq["prev_adj_close"]) - 1.0
    df_eq["unadjusted_log_return"] = np.log(df_eq["close_price"] / df_eq.groupby("stock_symbol")["close_price"].shift(1))

    # Quality & liquidity flags
    df_eq["is_zero_volume"] = (df_eq["trading_volume"].fillna(-1) == 0)
    df_eq["is_consecutive_session"] = (df_eq["sessions_since_prev_trade"] == 1)
    df_eq["is_extreme_jump"] = df_eq["log_return"].abs() > np.log(3.0)
    df_eq["date_str"] = df_eq["date"].dt.strftime("%Y-%m-%d")

    out_parquet = DATA_V2_DIR / "cleaned_stock_data.parquet"
    df_eq.to_parquet(out_parquet, index=False)

    df_splits_applied = pd.DataFrame(split_log)
    if not df_splits_applied.empty:
        df_splits_applied.to_csv(REPORTS_DIR / "v2_split_adjustment_log.csv", index=False)

    # Verify JKH & HAYL split discontinuities vanished
    jkh_jump = df_eq[(df_eq["stock_symbol"] == "JKH.N0000") & (df_eq["date"] == "2024-11-06")]
    jkh_check = {
        "raw_unadjusted_log_ret": round(float(jkh_jump["unadjusted_log_return"].iloc[0]), 4) if not jkh_jump.empty else None,
        "split_adjusted_log_ret": round(float(jkh_jump["log_return"].iloc[0]), 4) if not jkh_jump.empty else None,
    }

    summary = {
        "phase": 2,
        "gate": "GATE_02_CLEANING",
        "elapsed_seconds": round(time.time() - t0, 2),
        "calendar": cal_summary,
        "stock_cleaning": {
            "raw_parsed_rows": int(raw_total),
            "security_type_counts_raw": {str(k): int(v) for k, v in sec_counts.items()},
            "non_equity_dropped": int(non_equity_dropped),
            "duplicates_dropped": int(dups_dropped),
            "unmatched_calendar_dates_dropped": int(unmatched_cal),
            "final_cleaned_rows": int(len(df_eq)),
            "unique_equity_symbols": int(df_eq["stock_symbol"].nunique()),
            "unique_company_codes": int(df_eq["company_code"].nunique()),
            "date_min": str(df_eq["date"].min().date()),
            "date_max": str(df_eq["date"].max().date()),
            "zero_volume_rows_2001_2025": int(df_eq["is_zero_volume"].sum()),
            "non_consecutive_trade_rows": int((df_eq["sessions_since_prev_trade"] > 1).sum()),
            "extreme_jump_rows_gt_3x": int(df_eq["is_extreme_jump"].sum()),
            "splits_applied_count": int(sum(1 for x in split_log if x["status"] == "APPLIED")),
            "splits_skipped_count": int(sum(1 for x in split_log if x["status"] != "APPLIED")),
            "jkh_2024_11_06_split_verification": jkh_check,
        },
        "file_breakdown": file_stats,
    }

    import json
    with open(REPORTS_DIR / "v2_phase2_cleaning.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Phase 2 complete in {summary['elapsed_seconds']}s: {len(df_eq):,} cleaned equity rows across {df_eq['stock_symbol'].nunique()} symbols.")
    return summary


if __name__ == "__main__":
    run_phase2_cleaning()
