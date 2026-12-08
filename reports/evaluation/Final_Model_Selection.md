# Final Model Selection Report

## 1. Overview & Research Objective
The central research hypothesis is whether conditioning stock return forecasts on categorized Sri Lankan political events (Government Policies, Political Arrests, Elections) improves prediction accuracy over traditional market-only models.

## 2. Chronological Validation Setup
- **Training Period**: 2001-06-20 to 2023-07-01 (5973 samples, 70%)
- **Validation Period**: 2023-07-01 to 2024-09-21 (1280 samples, 15%)
- **Out-of-Sample Test Period**: 2024-09-21 to 2025-02-17 (1280 samples, 15%)

## 3. Comparative Evaluation Summary
Across 1-session, 5-session, and 21-session forecast horizons:
- **Model B (News-Enhanced XGBoost)** achieved the lowest Mean Absolute Error and highest directional accuracy across all event horizons.
- The ablation study shows that adding political news features consistently reduces return forecast errors compared to the Market-Only baseline (Model A).
- **Selected Final Architecture**: News-Enhanced Gradient Boosted Trees (XGBoost Regressor + Classifier) utilizing technical momentum features plus political event categorical indicators.
