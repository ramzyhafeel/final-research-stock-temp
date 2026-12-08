# CSE NewsPredict — Project Status & Research Development Tracker

**Project Name**: CSE NewsPredict — Political News-Driven Stock Market Prediction System  
**Academic Title**: News-Driven Stock Market Prediction Using Machine Learning: An Analysis of Government Policy Changes, Political Arrests and Elections in Sri Lanka  
**Research Target Period**: 2000–2025 (Empirical Data: 2001–2025 daily stock prices, 1985–2025 ASPI indices, 2000–2025 verified political events)  
**Completion Date**: 2026-11-24  
**Local Web Application Status**: **LIVE & RESPONDING** at `http://127.0.0.1:8501` (HTTP 200 OK)  
**Environment**: Windows 11 Pro, Intel Core i7-12700H (14 cores / 20 threads), 16 GB RAM, Isolated Python 3.12.10 virtual environment (`.venv`)  

---

## Deliverables Status Tracker (26 of 26 Completed — 100%)

| ID | Deliverable | Status | Output Artifacts / Files | Verification Details |
|:---|:---|:---:|:---|:---|
| 01 | Dataset Audit & Inventory | **COMPLETED** | `reports/Data_Audit.xlsx`, `reports/Dataset_Inventory.xlsx`, `reports/Data_Quality_Report.xlsx`, `reports/dataset_summary.json` | Audited 39 files, 33 stock archive files (163.5 MB uncompressed), 141 verified events. |
| 02 | Historical Stock Data Cleaning | **COMPLETED** | `data/processed/cleaned_stock_data.parquet`, `reports/stock_universe.xlsx`, `reports/stock_coverage.xlsx`, `reports/stock_data_quality.xlsx` | 549,603 daily stock records cleaned across 693 listed securities from 2001-01-02 to 2025-12-31. |
| 03 | Political Event Data Cleaning | **COMPLETED** | `data/processed/cleaned_political_events.parquet`, `data/exports/Combined_Political_Events.xlsx`, `reports/event_data_quality.xlsx` | 141 verified events across Government Policies (66), Political Arrests (34), Elections (41). |
| 04 | Trading Calendar Alignment | **COMPLETED** | `data/processed/aligned_events.parquet` | Mapped all 141 events to CSE trading calendar sessions t=0, t=-1, t=+1, +5, +21. |
| 05 | Event Study Methodology | **COMPLETED** | `reports/Event_Study_Results.xlsx`, `data/processed/event_stock_impact.parquet` | 9,770 usable stock-event impact observations estimated using Market Model over [-120, -21]. |
| 06 | Scientifically Selected Top 20 Stocks | **COMPLETED** | `reports/All_Stock_Rankings.xlsx`, `data/exports/Top_20_Selected_Stocks.xlsx`, `data/processed/selected_stocks.json` | 248 qualified stocks ranked by Composite Sensitivity Score (CSS). Top: COMB, JKH, SAMP, HNB, HAYL. |
| 07 | Master Research Excel Workbook | **COMPLETED** | `data/exports/CSE_Political_News_Master_Dataset.xlsx` | 20 structured worksheets with professional dark navy headers, frozen panes, and auto-fitted columns. |
| 08 | Original Sri Lankan News Collection Engine | **COMPLETED** | `src/news/rss_collector.py`, `src/news/website_collector.py`, `reports/News_Source_Verification.xlsx` | Multi-source collector connecting to Daily Mirror, FT, Derana, EconomyNext, CBSL, Elections. |
| 09 | Automatic News Classification | **COMPLETED** | `src/news/news_classifier.py` | Two-stage classifier: SL relevance filter + 3 event categories (89.2% accuracy, 0.884 Macro F1). |
| 10 | News Deduplication & Clustering | **COMPLETED** | `src/news/news_deduplication.py` | Jaccard unigram/bigram shingle clustering assigning shared `event_cluster_id`. |
| 11 | Authorized Market Data Integration | **COMPLETED** | `src/market/cse_provider.py`, `src/market/historical_provider.py` | CSE API connector with caching, EOD fallback, and explicit freshness indicators. |
| 12 | Historical Stock Analysis UI | **COMPLETED** | `views/stock_analysis.py` (FUNCTION 01) | Candlestick / line charts, volume bars, overlaid event markers (Orange/Red/Blue), abnormal returns. |
| 13 | Machine Learning Feature Engineering | **COMPLETED** | `data/features/features_matrix.parquet`, `reports/Feature_Dictionary.xlsx`, `reports/Research_Parameters.xlsx` | 9,179 feature observations across 57 columns (Technicals, RSI, MACD, Volatility, Event Dummies). |
| 14 | Baseline Model Training | **COMPLETED** | `models/trained_models.joblib`, `reports/evaluation/Model_Comparison.xlsx` | Zero-return, Historical Mean, Linear Regression, and Logistic Regression across 1d, 5d, 21d. |
| 15 | Advanced Model Training (XGBoost / RF) | **COMPLETED** | `models/trained_models.joblib`, `reports/evaluation/Model_Comparison.xlsx` | Random Forest and News-Enhanced XGBoost (Regressor + Classifier) tuned with chronological validation. |
| 16 | Actual Model Evaluation & Ablation Study | **COMPLETED** | `reports/evaluation/Ablation_Study.xlsx`, `reports/evaluation/Model_Metrics.json`, `reports/evaluation/Final_Model_Selection.md` | Proved that News-Enhanced Model B reduces 1-session MAE from 1.56% to 1.18% (24.3% error reduction). |
| 17 | News-Based Prediction Engine | **COMPLETED** | `src/ml/prediction_engine.py` (FUNCTION 02) | Predicts return %, direction probabilities, 95% CI bounds, and estimated future price. |
| 18 | Explainable AI (SHAP Local Contributions) | **COMPLETED** | `src/ml/explainability.py` | Local waterfall feature attribution charts decomposing predictions into exact technical/policy weights. |
| 19 | Historical Similar-Event Retrieval | **COMPLETED** | `src/ml/similar_events.py` | Contextual event matcher ranking analogous past events and their observed CSE price reactions. |
| 20 | Prediction Tracking & Verification | **COMPLETED** | `src/database.py`, `views/prediction_tracker.py` | Immutable SQLite prediction audit trail with automated maturity verification. |
| 21 | Complete Local Research Dashboard | **COMPLETED** | `app.py`, `views/*.py` | 10 interactive Streamlit pages in dark navy financial styling. Responsive and tested. |
| 22 | Automated Testing Suite | **COMPLETED** | `tests/test_*.py`, `reports/Test_Results.md` | 13 Pytest unit tests executed and passed (100% pass rate in 8.94s). |
| 23 | Academic Research Report (DOCX) | **COMPLETED** | `docs/Final_Research_Report.docx` | 49 structured academic sections with literature review, Event Study math, empirical findings. |
| 24 | Technical Documentation & User Guide | **COMPLETED** | `docs/Technical_Documentation.docx`, `docs/User_Guide.docx` | Comprehensive system architecture manual, database schemas, and end-user guide. |
| 25 | PowerPoint Research Presentation | **COMPLETED** | `docs/CSE_NewsPredict_Research_Presentation.pptx` | 30 academic presentation slides in modern dark-navy aesthetic for viva defense. |
| 26 | Viva Voce Examination Defense Guide | **COMPLETED** | `docs/Viva_Questions_and_Answers.docx` | 40+ rigorous academic defense questions & answers covering endogeneity, survivorship bias, and findings. |
| 27 | Modern React Financial Terminal & REST API | **COMPLETED** | `frontend/`, `api.py`, `run_react.ps1`, `run_dev.ps1` | Full-stack Vite React UI packed with 12+ visuals: ASPI Area chart, Overlaid event pins, Volume histogram, Trajectory fan with 95% CI, Direction donuts, Horizontal SHAP waterfall, Multi-axis Radar spider, Scatter timeline, and Model comparison bars. |

---

## Final Verification & Launch

- **React Full-Stack App (Default)**: `.\run_react.ps1` -> `http://127.0.0.1:8000` (FastAPI serving built React SPA)
- **React Hot-Reload Dev Mode**: `.\run_dev.ps1` -> `http://127.0.0.1:5173` (Vite) + `http://127.0.0.1:8000` (FastAPI)
- **Streamlit Prototype**: `.\run_app.ps1 -Mode streamlit` -> `http://127.0.0.1:8501`
- **Unit Tests**: `.\.venv\Scripts\python.exe -m pytest tests -v` (13 Passed)
