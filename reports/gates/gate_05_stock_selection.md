# Phase 5 Gate Report: Training-Only Top 20 Stock Selection

**Status**: **PASSED**  
**Date**: 2026-11-25

## 1. What Was Done
- Locked chronological split protocol in `config/splits.yaml` prior to any stock selection or modeling (`Train: 2000-01-03..2021-12-31`, `Validation: 2022-01-01..2023-12-31`, `Test: 2024-01-01..2025-12-31` [LOCKED], with `21`-session purge/embargo and 5 expanding walk-forward CV folds inside `2000–2023`).
- Executed objective training-period-only stock selection (`src/v2/stock_selection.py`) using events whose `[0,+21]` target window closed on or before `2021-12-31`.
- Applied liquidity & coverage filters: `>= 30` total training events, `>= 5` events in each category, median estimation coverage `>= 70/100` sessions, median daily turnover `>= Rs. 500,000`, and `>= 150` active trading days in `2020–2021`.
- Ranked the `52` qualified stocks by equal-category-weighted `CSS` (`0.5 * winsorized_95(|SCAR[0,+1]|) + 0.5 * winsorized_95(|SCAR[0,+5]|)`), checked ranking robustness across 4 alternative weightings, and froze the Top 20 list in `config/frozen_top20_stocks.yaml` and `data/v2/selected_stocks.json`.

## 2. Key Verified Numbers
- **Qualified Universe**: `52` liquid equities (all training data `<= 2021-12-31`).
- **Frozen Top 20 Symbols**: `SHL.N0000`, `AEL.N0000`, `TJL.N0000`, `SPEN.N0000`, `ALUM.N0000`, `HNB.N0000`, `PLC.N0000`, `LGL.X0000`, `TKYO.N0000`, `LOLC.N0000`, `DIAL.N0000`, `JINS.N0000`, `COMB.N0000`, `JKH.N0000`, `LIOC.N0000`, `VFIN.N0000`, `SAMP.N0000`, `COMB.X0000`, `DIST.N0000`, `GRAN.N0000`.
- **Sector Representation (10 GICS Sectors)**: Capital Goods (`4`), Banks (`4`), Diversified Financials (`3`), Materials (`2`), Food Beverage & Tobacco (`2`), Insurance (`1`), Telecommunication Services (`1`), Utilities (`1`), Energy (`1`), Consumer Durables & Apparel (`1`).
- **Ranking Robustness vs Equal-Weighted CSS**:
  - Event-count weighted: Spearman $\rho = 0.9839$ (`18/20` overlap, Jaccard `0.8182`)
  - Policy-heavy (`0.50/0.25/0.25`): Spearman $\rho = 0.9723$ (`17/20` overlap, Jaccard `0.7391`)
  - Election-heavy (`0.25/0.25/0.50`): Spearman $\rho = 0.9589$ (`18/20` overlap, Jaccard `0.8182`)
  - Pure Median `|SCAR|`: Spearman $\rho = 0.6101$ ($p = 2\times 10^{-6}$, `14/20` overlap)

## 3. Output Artifacts
- `config/splits.yaml`
- `config/frozen_top20_stocks.yaml`
- `data/v2/selected_stocks.json`
- `reports/All_Stock_Rankings_v2.xlsx`
- `reports/v2_phase5_stock_selection.json`

## 4. Gate 5 Checks
- [x] Selection uses strictly `<= 2021-12-31` data (`0` validation/test leakage).
- [x] Liquidity, coverage, and equal-category-weight rules verified.
- [x] Ranking robustness verified across 4 alternative specifications.
- [x] Frozen Top 20 list saved before feature engineering, modeling, or test evaluation.

**Gate 5 Verdict**: **PASS** -> Proceed to Phase 6 & 7 (Split Protocol Verification, Leakage Tests, & Feature Engineering).
