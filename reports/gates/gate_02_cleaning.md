# Phase 2 Gate Report: Clean Data & CSE Trading Calendar

**Status**: **PASSED**  
**Date**: 2026-11-25

## 1. What Was Done
- Built the authoritative CSE trading calendar and daily market series (`src/v2/calendar_and_indices.py`) -> `data/v2/market_indices.parquet` and `data/v2/trading_calendar.parquet`:
  - Parsed `07Market Indices - Daily.xls` fixing the dual-row header offset (`row 3` vs `row 4`) and removing `1` duplicate row (`2010-06-30`).
  - Normalized `11Market Statistics-Daily.xls` unit transition on `2025-01-01` (pre-2025 Rs. Millions -> Rs., `'000` shares -> shares).
  - Merged daily valuation ratios (`PER`, `PBV`, `DY`) from `10Market Ratios - Daily.xls`.
- Parsed corporate share splits (`src/v2/corporate_actions.py`) from all 17 sheets (`2009–2025`) of `05Sub Division (Share Splits).xls` -> `data/v2/share_splits.parquet`.
- Built the comprehensive multi-format stock cleaning pipeline (`src/v2/stock_cleaning.py`) -> `data/v2/cleaned_stock_data.parquet`:
  - Parsed all `26` yearly stock archives (`2000–2025`) across **all sheets** (recovering Q2–Q4 2021 and Q2–Q4 2022 that v1 dropped).
  - Handled 3-column (`2000`), dual-block (`2001`, normalizing `COMB-N-000` -> `COMB.N0000`), company-blocked (`2002–2015`, including lookahead for `2009` initial `AAIC` rows), and tabular (`2016–2025`) layouts.
  - Repaired all `1,137` column-shifted rows in `2023 Data.csv` caused by unquoted `>= 1,000` comma-formatted prices (`ok=1,137, fail=0`), verified on `CTC.N0000` (Sept 2023).
  - Excluded non-equity securities (`W` warrants, `D` debentures, `P` preference, `R` rights, `U` units; `20,568` rows dropped) without coercing warrants to `N`.
  - Applied backward split adjustment (`132` splits applied, `1` skipped where raw data showed no drop) and flagged zero-volume, non-consecutive, and `>3x` unexplained jump observations.

## 2. Key Verified Numbers
- **Market Indices (`1985-01-02` to `2025-12-31`)**: `9,772` sessions (`6,198` sessions in `2000–2025`); S&P SL20 covers `3,210` sessions starting `2012-06-27`; `0` missing market turnover values in `2000–2025`.
- **Cleaned Stock Panel (`2000-01-03` to `2025-12-31`)**:
  - Raw parsed rows: `1,258,679`
  - Non-equity dropped (`""`, `D`, `P`, `R`, `U`, `W`): `20,568`
  - Duplicate `(date, stock_symbol)` dropped: `3,493`
  - Unmatched calendar dates dropped: `189`
  - **Final cleaned equity rows**: `1,234,429` across `397` equity symbols (`372` companies)
  - Zero-volume rows (`2001–2025`): `33`
  - Non-consecutive trade rows (`sessions_since_prev_trade > 1`): `138,544`
  - Remaining extreme jumps (`|log_ret| > ln(3)`, e.g. pre-2009 `RCL` 2004/2007): `94` (`0.0076%`)
- **Split Adjustment Verification (`JKH.N0000` on `2024-11-06`)**:
  - Unadjusted log return: `-2.3049`
  - Split-adjusted log return: `-0.0024`

## 3. Output Artifacts
- `data/v2/market_indices.parquet`
- `data/v2/trading_calendar.parquet`
- `data/v2/share_splits.parquet`
- `data/v2/cleaned_stock_data.parquet`
- `reports/v2_split_adjustment_log.csv`
- `reports/v2_phase2_cleaning.json`

## 4. Gate 2 Checks
- [x] All 26 yearly stock archives and all multi-quarter sheets (`2021 Q1-Q4`, `2022 Q1-Q4`) parsed completely.
- [x] Trading calendar strictly monotonic, deduplicated, unit-normalized across `2025-01-01`.
- [x] `2023 Data.csv` unquoted-comma shift repaired `1,137 / 1,137`.
- [x] `JKH` Nov 2024 10:1 split and `131` other splits verified and backward-adjusted.

**Gate 2 Verdict**: **PASS** -> Proceed to Phase 3 (Master Event Table & Trading Calendar Alignment).
