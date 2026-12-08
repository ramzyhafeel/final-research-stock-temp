"""Parses CSE share splits (05Sub Division) and corporate actions for backward price adjustment."""

from __future__ import annotations
import re
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from src.v2.config_loader import RAW_STOCK_DIR, DATA_V2_DIR


def _extract_company_code(val: str) -> Optional[str]:
    if not val or str(val).lower() == "nan":
        return None
    s = str(val).strip().upper()
    # Handle formats like "SUN.N0000", "COMB-N-0000", "JKH", "C I C Holdings PLC (N & X)"
    m = re.match(r"^([A-Z0-9]{2,8})[.\-][NXPR]", s)
    if m:
        return m.group(1)
    if re.match(r"^[A-Z0-9]{2,8}$", s):
        return s
    return None


def _extract_sec_type(val: str) -> str:
    if not val:
        return "ALL"
    s = str(val).upper()
    if "-X-" in s or ".X" in s or "NON-VOTING" in s or "NON VOTING" in s:
        return "X"
    if "-N-" in s or ".N" in s or "VOTING" in s:
        return "N"
    return "ALL"


def parse_share_splits() -> pd.DataFrame:
    """Parse all sheets (2009-2025) of 05Sub Division (Share Splits).xls into a clean splits table."""
    path = RAW_STOCK_DIR / "05Sub Division (Share Splits).xls"
    xl = pd.ExcelFile(path, engine="calamine")
    records: List[Dict] = []

    for sh in xl.sheet_names:
        df = pd.read_excel(xl, sheet_name=sh, header=None)
        hdr_idx = None
        for r in range(min(8, len(df))):
            row_txt = " ".join(str(x) for x in df.iloc[r].values if pd.notna(x)).upper()
            if "OLD PROPORTION" in row_txt and "NEW PROPORTION" in row_txt:
                hdr_idx = r
                break
        if hdr_idx is None:
            continue

        hdrs = [str(x).strip().upper() for x in df.iloc[hdr_idx].values]
        col_cid = next((i for i, h in enumerate(hdrs) if "COMPANY ID" in h), None)
        col_sec = next((i for i, h in enumerate(hdrs) if h == "SECURITY"), None)
        col_name = next((i for i, h in enumerate(hdrs) if "COMPANY NAME" in h or "SHORT NAME" in h), None)
        col_old = next((i for i, h in enumerate(hdrs) if "OLD PROPORTION" in h), None)
        col_new = next((i for i, h in enumerate(hdrs) if "NEW PROPORTION" in h), None)
        col_eff = next((i for i, h in enumerate(hdrs) if "EFFECTIVE DATE" in h), None)

        if col_old is None or col_new is None or col_eff is None:
            continue

        for r in range(hdr_idx + 1, len(df)):
            row = df.iloc[r]
            vals = [x for x in row.values if pd.notna(x)]
            if not vals:
                continue

            # Handle occasional missing Date of Announcement column shifting cells left in 2021/2022
            eff_raw = row.iloc[col_eff] if col_eff < len(row) else None
            old_raw = row.iloc[col_old] if col_old < len(row) else None
            new_raw = row.iloc[col_new] if col_new < len(row) else None

            eff_dt = pd.to_datetime(eff_raw, errors="coerce")
            old_p = pd.to_numeric(old_raw, errors="coerce")
            new_p = pd.to_numeric(new_raw, errors="coerce")

            # Fallback if row was shifted left by 1 due to missing Date of Announcement
            if (pd.isna(eff_dt) or pd.isna(old_p) or pd.isna(new_p)) and col_eff >= 1:
                eff_dt2 = pd.to_datetime(row.iloc[col_eff - 1], errors="coerce")
                old_p2 = pd.to_numeric(row.iloc[col_old - 1], errors="coerce")
                new_p2 = pd.to_numeric(row.iloc[col_new - 1], errors="coerce")
                if pd.notna(eff_dt2) and pd.notna(old_p2) and pd.notna(new_p2):
                    eff_dt, old_p, new_p = eff_dt2, old_p2, new_p2
                    cid_shift = -1
                else:
                    cid_shift = 0
            else:
                cid_shift = 0

            if pd.isna(eff_dt) or pd.isna(old_p) or pd.isna(new_p) or old_p <= 0 or new_p <= 0:
                continue

            code = None
            sec_raw = ""
            if col_sec is not None and (col_sec + cid_shift) >= 0:
                sec_raw = str(row.iloc[col_sec + cid_shift])
                code = _extract_company_code(sec_raw)
            if code is None and col_cid is not None and (col_cid + cid_shift) >= 0:
                cid_raw = str(row.iloc[col_cid + cid_shift])
                code = _extract_company_code(cid_raw)
                if not sec_raw:
                    sec_raw = cid_raw

            name_raw = str(row.iloc[col_name + cid_shift]).strip() if (col_name is not None and (col_name + cid_shift) >= 0 and pd.notna(row.iloc[col_name + cid_shift])) else ""
            if code is None:
                code = _extract_company_code(name_raw)
            if not code:
                continue

            sec_type = _extract_sec_type(sec_raw + " " + name_raw)
            # Exclude warrant splits like JKH-W-0022
            if "-W-" in sec_raw.upper() or "(W0" in name_raw.upper():
                continue

            # Split multiplier: pre-split price * (old_p / new_p) = post-split price equivalent
            price_mult = float(old_p) / float(new_p)
            records.append({
                "company_code": code,
                "sec_type": sec_type,
                "company_name": name_raw,
                "effective_date": eff_dt.normalize(),
                "old_proportion": float(old_p),
                "new_proportion": float(new_p),
                "price_multiplier": price_mult,
                "source_sheet": sh.strip(),
            })

    df_splits = pd.DataFrame(records)
    if not df_splits.empty:
        df_splits = (
            df_splits.drop_duplicates(subset=["company_code", "sec_type", "effective_date", "old_proportion", "new_proportion"])
            .sort_values(["company_code", "effective_date"])
            .reset_index(drop=True)
        )
    df_splits.to_parquet(DATA_V2_DIR / "share_splits.parquet", index=False)
    return df_splits


def parse_bonus_issues_summary() -> pd.DataFrame:
    """Parse 03Capitalization of Reserves (Bonus Issues).xls metadata for audit & jump-flagging."""
    path = RAW_STOCK_DIR / "03Capitalization of Reserves (Bonus Issues).xls"
    xl = pd.ExcelFile(path, engine="calamine")
    records = []
    for sh in xl.sheet_names:
        if not any(str(y) in sh for y in range(2000, 2026)):
            continue
        df = pd.read_excel(xl, sheet_name=sh, header=None)
        for r in range(len(df)):
            vals = [x for x in df.iloc[r].values if pd.notna(x)]
            if len(vals) >= 3:
                row_txt = " ".join(str(x) for x in vals)
                if any(k in row_txt.lower() for k in ["capitalisation", "no records", "company", "allotment"]):
                    continue
                records.append({"year_sheet": sh.strip(), "raw_summary": row_txt[:200]})
    return pd.DataFrame(records)


if __name__ == "__main__":
    sp = parse_share_splits()
    print(f"Parsed {len(sp)} share split records across {sp['company_code'].nunique()} companies.")
    print(sp[sp["company_code"].isin(["JKH", "COMB", "SAMP", "HAYL", "CCS", "DIST", "HHL", "SUN"])].to_string(index=False))
