# Model Card: CSE NewsPredict v2 Champion (`Ensemble_XGBoost_HistGB`)

- **Version**: 2.0.0 (`git=2eec963`, `config_hash=fd6b569a289b4944`)
- **Run Date**: 2026-11-26T00:48:22
- **Task**: Multi-horizon log-return regression and calibrated UP/DOWN probability forecasting across 20 liquid, event-sensitive CSE equities.
- **Primary Horizon**: `h = 5` trading sessions (secondary: `h = 1, 21`).
- **Training Data**: `2000-02-03` to `2023-12-31` (purged by `>= 21` sessions before `2024-01-01`).
- **Held-Out Test Data**: `2024-01-01` to `2025-12-31` (`n = 9283` stock-session rows), evaluated **once**.
- **Calibration**: Isotonic Regression fitted strictly on `2000–2023` walk-forward validation out-of-fold probabilities.
- **Prediction Intervals**: Adaptive volatility-normalized split-conformal (`q80_adp=3.0033`, `q95_adp=5.8792`) calibrated strictly on validation OOF residuals.
- **Test Performance at `h = 5`**:
  - `OOS R² = +0.03311` (95% monthly block-bootstrap CI: `[-0.00035, +0.07052]`)
  - `MAE = 0.03102`, `RMSE = 0.04429`
  - `Directional Accuracy = 53.72%` (Always-Up baseline in bull run = `50.44%`)
  - `Balanced Accuracy = 49.33%`, `ROC-AUC = 0.5418`, `Brier = 0.25372`, `ECE = 0.07767`
  - Empirical Conformal Coverage: `80% -> 77.93%`, `95% -> 95.02%`
- **Limitations & Ethical Note**: Historical political events are date-only (`0/142` intraday timestamps) and have no archival news article body text (`Set C` uses structured category/stage/recency features only). This system is an academic research prototype and **not investment advice**.
