# Phase 10 & 11 Gate Report: Frozen Held-Out Test, Statistics & Registry

**Status**: **PASSED**  
**Date**: 2026-11-26  
**Git Commit**: `2eec963` | **Config Hash**: `fd6b569a289b4944` | **Test Executed**: **ONCE** (`results/final_test_run_lock.json`)

## 1. What Was Done
- Executed the single locked held-out Test run (`2024-01-01` to `2025-12-31`, `n = 9,283` at `h = 5`) using frozen hyperparameters, frozen `Isotonic` calibration, and frozen `Adaptive Volatility-Normalized Split-Conformal` quantiles (`src/v2/final_test_and_stats.py`).
- Computed 95% monthly block-bootstrap confidence intervals, Newey–West HAC Diebold–Mariano & Clark–West nested tests, Model Confidence Set (MCS), Holm/BH-FDR corrections, sub-period & per-stock breakdowns, Fold 3–5 permutation importance, SHAP attributions, and an illustrative long/flat transaction-cost sanity check (`0.56%` one-way / `1.12%` round-trip CSE fee).
- Built the Single-Source-of-Truth Registry (`results/registry.parquet` + `results/registry.json`), saved the production bundle (`models/v2/champion_bundle.joblib`), and generated `models/v2/MODEL_CARD.md`.

## 2. Key Verified Test Results (`2024–2025`, `h = 5` Primary)
- **Champion (`Ensemble_XGBoost_HistGB`)**:
  - `OOS R² = +0.03311` (95% CI: `[-0.00035, +0.07052]`, `n = 9,283`)
  - `MAE = 0.03102`, `RMSE = 0.04425` (beats Expanding Mean `DM = 2.203, p = 0.0276; CW p = 0.00053`, Holm-DM `p = 0.1931`)
  - `Directional Accuracy = 53.72%` vs `Always-Up = 50.44%` (daily paired `t = 2.34, p = 0.0199`)
  - `Calibrated Classifier`: `BalAcc = 49.33%`, `ROC-AUC = 0.5418`, `Brier = 0.25372`, `ECE = 0.07767` (base-rate drift from `44.4%` pre-2024 UP rate to `50.44%` in 2024–2025 caused isotonic under-prediction of UP probabilities)
- **Other Models (`h = 5`, Set C, in 95% MCS)**: `RandomForest` (`OOS R² = +0.03903`, `MCS p = 1.000`), `CatBoost` (`+0.03705`, `MCS p = 0.742`), `XGBoost` (`+0.03291`), `HistGB` (`+0.03228`), `LightGBM` (`+0.02795`), `ExtraTrees` (`+0.02004`). `Ridge` (`-0.00459`), `ElasticNet` (`-0.00927`), `Momentum` (`-0.92429`).
- **Leakage Alarm Check**: Passed across all horizons (`h=5` max `dir_acc = 54.20% < 65%`, max `OOS R² = 0.03903 < 0.15`).
- **RQ7 Direct Answer (Does Political News `Set C` Beat `Set A`/`Set B` OOS?)**:
  - Full Test (`n = 9,283`): `Set C vs Set A`: $\Delta R^2 = +0.00740$ (`DM p = 0.509, CW p = 0.074`); `Set C vs Set B`: $\Delta R^2 = +0.00714$ (`DM p = 0.532, CW p = 0.128`, `Holm p = 1.000`). **Not statistically significant.**
  - Inside 2024–2025 Event Windows (`in_event_window_5 == 1, n = 1,049`): `Set B (Market+Macro)` achieved `OOS R² = +0.0973` (`DirAcc = 62.15%`) vs `Set A = +0.0658` vs `Set C = +0.0438` (`DirAcc = 53.00%`). Political category/stage indicators did **not** improve out-of-sample forecasting over Market+Macro features.
- **Adaptive Conformal Empirical Coverage on Test**:
  - `h=1`: `80% -> 80.17%`, `95% -> 95.35%` (`n=9,370`)
  - `h=2`: `80% -> 79.65%`, `95% -> 95.37%` (`n=9,348`)
  - `h=5`: `80% -> 77.93%`, `95% -> 95.02%` (`n=9,283`)
  - `h=10`: `80% -> 78.67%`, `95% -> 95.10%` (`n=9,187`)
  - `h=21`: `80% -> 79.61%`, `95% -> 94.68%` (`n=8,971`)
- **Economic Sanity Check (Illustrative, Non-Advice)**: `Long/Flat` (`8.68%` avg invested) returned `-0.18%` net (`Sharpe = -0.012`, `MaxDD = -10.75%`) vs `Buy-and-Hold +97.05%` (`Sharpe = 1.822`, `MaxDD = -20.27%`) during the 2024–2025 rally.

## 3. Output Artifacts
- `results/registry.parquet`, `results/registry.json`, `results/final_test_run_lock.json`
- `models/v2/champion_bundle.joblib`, `models/v2/MODEL_CARD.md`
- `data/v2/test_predictions_h5.parquet`, `data/v2/test_metrics.parquet`, `data/v2/rq7_statistical_tests.parquet`, `data/v2/test_per_stock_h5.parquet`, `data/v2/feature_importance_h5.parquet`, `data/v2/test_event_paths.parquet`

## 4. Gate 10 & 11 Checks
- [x] Final Test run executed ONCE under frozen git commit `2eec963` and config hash `fd6b569a289b4944`.
- [x] Leakage alarm verified (`h=5` OOS R² <= 0.15, dir_acc <= 65%).
- [x] Honest negative/non-significant RQ7 finding reported with DM/CW tests and 95% CIs.
- [x] Single-Source-of-Truth Registry (`results/registry.parquet` + `results/registry.json`) populated.

**Gate 10 & 11 Verdict**: **PASS** -> Proceed to Phase 12 (News Engine & NLP) and Phase 13 (20 Charts + Registry Consistency).
