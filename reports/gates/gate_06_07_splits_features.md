# Phase 6 & 7 Gate Report: Split Protocol, Causal Features & Leakage Audit

**Status**: **PASSED**  
**Date**: 2026-11-25

## 1. What Was Done
- Built the strictly causal daily ML panel (`src/v2/feature_engineering.py`) for the `20` frozen stocks (`2000-02-03` to `2025-12-31`, `91,897` stock-session rows) -> `data/v2/ml_panel.parquet` and `data/v2/feature_sets.json`.
- Documented every feature's source, availability time, and leakage review in `reports/Feature_Dictionary_v2.xlsx`.
- Pre-registered primary selection metric (`OOS R²` vs expanding historical mean at `h = 5`) and Leakage Alarm (`dir_acc > 65%` or `R² > 0.15` at `h = 5`) in `config/selection.yaml`.
- Implemented purged, cluster-isolated 5-fold expanding-window walk-forward CV (`src/v2/splits_and_leakage.py`) and executed all 4 automated leakage checks prior to modeling.

## 2. Key Verified Numbers
- **Total Panel Rows**: `91,897` (`Train: 73,342`, `Validation: 9,144`, `Test [LOCKED]: 9,411`) across `20` frozen stocks.
- **Event Arrival Rows (`t0 == t+1`)**: `Train: 1,544`, `Validation: 311`, `Test: 176`.
- **Feature Set Dimensions**:
  - `Set A (Market Only)`: `31` features
  - `Set B (Market + Macro)`: `37` features
  - `Set B + Policy`: `45` features
  - `Set B + Arrest`: `45` features
  - `Set B + Election`: `52` features
  - `Set C (Full)`: `73` features
- **Target `h=5` Raw UP (`ret > 0`) Base Rates**: `Train: 44.71%`, `Validation: 43.12%`, `Test: 50.44%`.
- **Automated Leakage Audit Results (all 4 checks PASSED)**:
  - **(a) Max Feature-Target Correlation & Shift Collapse**: Max `|corr|` with `target_ret_1 = 0.11092`, `target_ret_5 = 0.19086` (`< 0.25`); at `h=1` Fold 5 Ridge `OOS R²` collapses from `+0.030844` to `+0.004192` (`-86%`) when features are shifted by 1 session (`-0.00044` at 21-day shift).
  - **(b) Label Permutation Test**: Fold 5 Ridge `OOS R² = -0.000991`, `DirAcc = 43.18%` (chance baseline).
  - **(c) Timestamp & Purge Audit**: `100%` of events satisfy `t0_date > event_date` under Rule B; minimum purge gap across all 5 walk-forward folds = `22` trading sessions (`>= 21`).
  - **(d) Fold Isolation Audit**: Fold 5 `StandardScaler.n_samples_seen_ = 71,185 == len(train_idx)` (`0` validation/test rows touched).

## 3. Output Artifacts
- `config/selection.yaml`
- `data/v2/ml_panel.parquet`
- `data/v2/feature_sets.json`
- `reports/Feature_Dictionary_v2.xlsx`
- `reports/v2_phase7_features.json`
- `reports/v2_phase6_leakage_audit.json`

## 4. Gate 6 & 7 Checks
- [x] Zero global imputation or future-data leakage in any feature.
- [x] `>= 21`-session purge/embargo and cluster isolation verified across all 5 folds.
- [x] All 4 automated leakage tests passed.

**Gate 6 & 7 Verdict**: **PASS** -> Proceed to Phase 8 & 9 (Walk-Forward Validation, Optuna Tuning, Calibration & Conformal Intervals).
