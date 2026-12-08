# Phase 1 Gate Report: Workspace & Raw Data Audit

**Status**: **PASSED**  
**Date**: 2026-11-25  
**Originals Preserved**: Yes (`stock-data/`, `events-data/`, `ref/` untouched)

## 1. What Was Done
- Recursively inventoried all files in the workspace (`stock-data/`, `events-data/`, `src/`, `views/`, `frontend/`, `reports/`, `tests/`).
- Audited market index daily series (`07Market Indices - Daily.xls`), daily market statistics (`11Market Statistics-Daily.xls`), daily valuation ratios (`10Market Ratios - Daily.xls`), GICS daily indices (`39GICS-Daily.xlsx`), all 33 yearly stock price files across 4 ZIP archives (`30..33*.zip`), and all 6 corporate action workbooks (`01..06*.xls`).
- Audited all 4 raw political event files (`Master_Events.csv`, `Elections.csv`, `Government_Policies.csv`, `Sri_Lanka_Events_CSE_2000_2025.xlsx`).
- Built a preliminary CSE trading calendar from `07Market Indices - Daily.xls` (`1985-01-02` to `2025-12-31`, focusing on `2000-01-01` to `2025-12-31`) and computed the market-reaction-gap distribution under both Rule A (`t0 >= event_date`) and conservative Rule B (`t0 > event_date` for date-only events).
- Audited the existing v1 codebase to diagnose why v1 produced unrealistic metrics (`68.4%` 1d accuracy).

## 2. Key Audit Numbers (Observed Directly from Raw Files)
### Market Indices & Statistics
- **ASPI (`07Market Indices - Daily.xls`)**: `9,773` rows (`1985-01-02` to `2025-12-31`), `1` duplicate date (`2010-06-30`), `0` non-positive values; `6,199` trading days in `2000-01-01`..`2025-12-31`.
- **S&P SL20**: `3,210` valid trading days starting `2012-06-27` through `2025-12-31` (missing prior to `2012-06-27`).
- **Milanka Price Index**: `7,835` valid trading days (`1985-01-02` to `2023-03-31`, discontinued thereafter).
- **Daily Market Stats (`11Market Statistics-Daily.xls`)**: `6,198` rows (`2000-2025`) with equity turnover, shares traded, trade count, and market cap.
- **Daily Market Ratios (`10Market Ratios - Daily.xls`)**: `6,200` rows (`2000-2025`) with PER (`4.4–29.5`), PBV (`0.5–3.5`), and Dividend Yield (`1.0–10.8%`).
- **Major Market Closures (>=7 calendar days, 2000–2025)**: New Year weeks (`2006-04-10..17`, `2009-04-08..15`), COVID-19 initial halt (`2020-03-13..20`), COVID-19 52-day closure (`2020-03-20..2020-05-11`), and 2022 economic crisis 17-day halt (`2022-04-08..2022-04-25`).

### Stock Price Archives & Corporate Actions
- **2000–2025 Yearly Price Files**: 26 yearly files across `30..33*.zip` (plus `1991-1999` files).
- **Formats Identified**:
  - `2000 data.xls`: 3-column `(Date, Code, Price)` format (`19,254` valid rows).
  - `2001 data.xls`: Dual-block `(cols 0-3)` + `(cols 10-12)` format with truncated 10-char security IDs (`COMB-N-000`).
  - `2002–2015`: Company-blocked format (note `2009 Data.xls` has `53` `AAIC` rows before the first `Company Id` header at row 63).
  - `2016–2025`: Tabular format (`2021 Data.xls` and `2022 Data.xls` contain 4 sheets `Q1–Q4` totaling `63,171` and `61,093` valid rows; `2023 Data.csv` has `109` zero-volume rows).
- **Corporate Actions (`01..06*.xls`)**: Share splits (`05Sub Division`), bonus issues (`03Capitalization`), scrip dividends (`02Scrip`), rights issues (`04Rights`), cash dividends (`01Dividends`), and listings/delistings (`06New Listings & De-listings`). Critical unadjusted splits found in `05Sub Division` include `JKH` (1:10 on `2024-11-05`, inside test period), `HAYL` (1:10 on `2021-02-16`), `SAMP` (1:3 on `2021-03-23`), `CCS` (1:10 on `2022-03-03`), `DIST` (1:10 on `2018-02-20`), `COMB` (2:3 on `2010-06-21` and 1:2 on `2011-09-15`).

### Political Events
- **Raw Master Events (`Master_Events.csv`)**: `149` rows (`2000-02-14` to `2025-02-17`):
  - `Government Policy Decision`: `70`
  - `Election`: `45` (true breakdown inferred from titles/subcategories: Parliamentary `19`, Provincial `10`, Presidential `9`, Local `6`, Other `1`; `Elections.csv` mislabeled several Presidential/Provincial/Local rows as `Parliamentary`)
  - `Political Arrest`: `34`
- **Timestamps**: `0 / 149` events have intraday timestamps (all `149` are date-only; `0 / 34` arrests have `Arrest_Time_if_Available`).
- **Duplicates**: `7` exact duplicate real-world event pairs on identical dates (`2000-10-10`, `2001-01-23`, `2001-10-10`, `2001-12-05`, `2002-02-22`, `2002-03-22`, `2004-04-02`) plus `1` distinct same-date pair (`2000-02-14`: NSL levy & 2000 Budget).
- **Market Reaction Gap Distribution (raw 149 rows)**:
  - Rule A (`t0 >= event_date`): `{0d: 119, 1d: 6, 2d: 19, 3d: 2, 13d: 1, 25d: 1, 51d: 1}`.
  - Conservative Rule B (`t0 > event_date`, strictly next trading session for date-only events): `{1d: 83, 2d: 24, 3d: 29, 4d: 10, 13d: 1, 25d: 1, 51d: 1}`.

## 3. Critical v1 Flaws Diagnosed (Root Cause of v1 Failure)
1. **Direct Target Leakage in `src/ml/feature_engineering.py`**: Merged `effective_trading_date` (`t=0`) instead of `t-1`, placing `t=0` return inside `ret_lag1`.
2. **Global Imputation Leakage**: Imputed NaNs using full-sample medians before splitting.
3. **Missing 2021–2022 Stock Data**: Dropped Q2–Q4 sheets (`~93,000` rows) in `2021 Data.xls` and `2022 Data.xls`.
4. **Unadjusted Share Splits**: Treated 10:1 splits (including `JKH` in Nov 2024) as -90% crashes.
5. **Look-ahead Bias in Stock Selection**: Selected Top 20 stocks across 2000–2025 instead of training period only.
6. **Duplicate Events**: Retained 7 duplicate event pairs in `Master_Events.csv`.

## 4. Gate 1 Checks
- [x] Recursive workspace audit completed without modifying `stock-data/`, `events-data/`, or `ref/`.
- [x] Date ranges, category counts, missingness, duplicates, corporate actions, closures, and reaction gaps documented.
- [x] Package environment verified (`lightgbm 4.7.0`, `catboost 1.2.10`, `optuna 5.1.0`, `xgboost 3.4.1`, `shap 0.54.1`, `kaleido 1.5.2`, `plotly 7.1.0`, `statsmodels 0.15.0`, `scipy 1.18.1`, `streamlit 1.67.0`).
- [x] Git repository initialized for reproducible commit logging.

**Gate 1 Verdict**: **PASS** -> Proceed to Phase 2 (Clean Data & Trading Calendar).
