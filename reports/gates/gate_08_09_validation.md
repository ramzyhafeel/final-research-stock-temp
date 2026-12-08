# Phase 8 & 9 Gate Report: Walk-Forward Validation, Calibration & Conformal Prediction

**Status**: **PASSED**  
**Date**: 2026-11-26  
**Test Set Status**: **LOCKED & UNTOUCHED** (`2024-01-01..2025-12-31`)

## 1. What Was Done
- Ran 5-fold expanding-window walk-forward validation (`2000–2023`, `n = 45,457` out-of-fold validation predictions at `h = 5`) with `>= 22`-session purge/embargo and cluster isolation (`src/v2/modeling_and_tuning.py`).
- Tuned hyperparameters with Optuna (logged in `reports/v2_optuna_trials.csv`) at primary horizon `h = 5` across Ridge, Random Forest, ExtraTrees, HistGradientBoosting, XGBoost, LightGBM, and CatBoost (CPU, 12 threads).
- Evaluated 6 baselines (`Zero-Return`, `Expanding Historical Mean`, `Always-Up`, `Drift-252d`, `Momentum Last-Return`, `Event-Category Mean`), linear models (`Ridge`, `ElasticNet`, `LogisticRegression`), 6 tree families, a bounded neural experiment (`MLP_Bounded_DL`), and a validation-weighted top-2 ensemble (`Ensemble_XGBoost_HistGB`, weight `0.50 / 0.50`) across horizons `h = 1, 5, 21` and all 6 feature-set ablations (`Set A`, `Set B`, `Set B+Policy`, `Set B+Arrest`, `Set B+Election`, `Set C`).
- Verified **Leakage Alarm (Rule 5)** at `h = 5`: ALL models remained well below `65%` directional accuracy and `0.15` OOS R².
- Selected probability calibration (`Isotonic` vs `Platt`) and conformal interval rule (`Adaptive Volatility-Normalized Split-Conformal` vs `Standard Split-Conformal`) strictly on pre-test validation folds.

## 2. Key Verified Validation Numbers (Walk-Forward `2014–2023`, `n = 45,457` at `h = 5`)
- **Primary Horizon `h = 5` (Set C Full vs Baselines)**:
  - **`Ensemble_XGBoost_HistGB` (Champion)**: `OOS R² = +0.01249`, `MAE = 0.03323`, `DirAcc = 52.82%`, `BalAcc = 53.28%`, `ROC-AUC = 0.5545`, `Brier = 0.24499`, `ECE = 0.01598`
  - `XGBoost`: `OOS R² = +0.01168`, `MAE = 0.03321`, `DirAcc = 52.76%`, `BalAcc = 53.71%`, `ROC-AUC = 0.5584`, `Brier = 0.24466`
  - `HistGB`: `OOS R² = +0.01161`, `MAE = 0.03330`, `DirAcc = 52.72%`, `BalAcc = 53.07%`
  - `CatBoost`: `OOS R² = +0.01130`, `MAE = 0.03319`, `DirAcc = 52.60%`
  - `ExtraTrees`: `OOS R² = +0.01074`, `MAE = 0.03315`
  - `LightGBM`: `OOS R² = +0.00940`, `MAE = 0.03323`, `DirAcc = 53.07%`, `BalAcc = 53.80%`
  - `RandomForest`: `OOS R² = +0.00680`
  - `Baseline Expanding Mean`: `OOS R² = 0.00000`, `DirAcc = 44.47%`, `BalAcc = 50.00%`
  - `Baseline Zero-Return`: `OOS R² = +0.00006`, `DirAcc = 55.53%`, `BalAcc = 50.00%`
  - `Ridge`: `OOS R² = -0.00323`, `ElasticNet`: `-0.01491`, `Drift-252d`: `-0.01990`, `Momentum`: `-0.82139`
  - `MLP_Bounded_DL`: `OOS R² = -0.34899` (excluded from selection due to severe overfitting vs tree models)
- **Other Horizons (`Set C Full`)**:
  - `h = 1`: `RandomForest` `OOS R² = +0.02553` (`ROC-AUC = 0.5803`), `CatBoost` `+0.02201` (`0.5868`), `HistGB` `+0.02037`, `XGBoost` `+0.01829`.
  - `h = 21`: `ExtraTrees` `OOS R² = +0.00794` (`BalAcc = 52.95%`); deeper boosters decay below zero (`XGBoost -0.00814`, `LightGBM -0.02844`).
- **Validation Ablation (`h = 5`)**:
  - `LightGBM`: `Set A Market = +0.00235` -> `Set B (+Macro) = +0.00836` -> `Set C (+Political) = +0.00940`.
  - `Ridge`: `Set A = +0.00505` -> `Set B = +0.00745` -> `Set C = -0.00323` (linear model hurt by sparse political features).
- **Calibration & Conformal (Fold 5 `2022–2023` Out-of-Sample Check)**:
  - **Calibration**: Raw `Brier = 0.24413 (ECE = 0.03155)` | Platt `0.24358 (0.02768)` | **Isotonic `0.24350 (0.01921)`** -> **Isotonic selected**.
  - **Conformal Coverage**: Standard Split-Conformal `80% -> 62.28%`, `95% -> 86.02%` (undercovers in 2022 crisis) vs **Adaptive Volatility-Normalized Conformal `80% -> 80.95%`, `95% -> 95.98%`** -> **Adaptive selected**.

## 3. Output Artifacts
- `models/v2/frozen_validation_config.json`
- `data/v2/validation_oof_h5.parquet`
- `data/v2/validation_wf_metrics.parquet`
- `reports/v2_validation_metrics.csv`
- `reports/v2_optuna_trials.csv`

## 4. Gate 8 & 9 Checks
- [x] Leakage alarm verified (`max h=5 dir_acc < 65%`, `max h=5 OOS R² < 0.15`).
- [x] All baselines, 6 tree models, bounded DL experiment, and Set A/B/C ablations evaluated on identical walk-forward folds.
- [x] Champion (`Ensemble_XGBoost_HistGB`), calibration (`isotonic`), and conformal rule (`adaptive_vol_normalized`) frozen before touching the test set.

**Gate 8 & 9 Verdict**: **PASS** -> Commit frozen pre-test configuration, then execute Phase 10 & 11 (Final Held-Out Test Run ONCE + Statistical Tests + Registry).
