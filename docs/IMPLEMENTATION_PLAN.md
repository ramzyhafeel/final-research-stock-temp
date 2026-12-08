# CSE NewsPredict — Implementation Plan & Scientific Research Architecture

## 1. Executive Summary & Research Goal

**Academic Title**: News-Driven Stock Market Prediction Using Machine Learning: An Analysis of Government Policy Changes, Political Arrests and Elections in Sri Lanka.  
**System Name**: CSE NewsPredict  
**Core Objective**: Investigate whether conditioning stock return forecasts on categorized Sri Lankan political events (Government Policies, Political Arrests, Elections) yields statistically significant predictive improvement over traditional financial market models across 20 selected sensitive Colombo Stock Exchange (CSE) equities.

---

## 2. Research Phases & Architecture

### Phase 01: Comprehensive Workspace Audit
- Deep inspection of all source files in `events-data/` and `stock-data/`.
- Generation of `reports/Data_Audit.xlsx`, `reports/Dataset_Inventory.xlsx`, `reports/Data_Quality_Report.xlsx`, and `reports/dataset_summary.json`.
- Mapping schema discrepancies across historical CSE price file eras (1991–2000, 2001–2010, 2011–2020, 2021–2025).

### Phase 02: Environment & Hardware Configuration
- Virtual environment setup (`.venv`) on Python 3.12.10.
- Hardware adaptation: CPU thread parallelism (14 cores) on Intel Core i7-12700H.
- Creation of configuration templates (`config.yaml`, `.env.example`, automation PowerShell scripts).

### Phase 03: Modular System Architecture
```text
research/
├── events-data/                # Original historical event datasets (Read-only)
├── stock-data/                 # Original historical CSE market records (Read-only)
├── data/
│   ├── interim/                # Extracted and normalized raw formats
│   ├── processed/              # Parquet files (cleaned_stock_data, cleaned_political_events)
│   ├── features/               # Tabular ML feature matrices
│   ├── exports/                # Master Excel, Top 20 stocks
│   ├── news_cache/             # SQLite news database & cache
│   └── market_cache/           # Market quotes cache
├── src/
│   ├── data_ingestion.py       # Ingests and standardizes raw CSVs/XLS/XLSX
│   ├── stock_preprocessing.py  # Cleaning, corporate actions, survivorship bias handling
│   ├── event_preprocessing.py  # Standardizing political events into 3 main categories
│   ├── event_alignment.py      # CSE trading calendar alignment (t=0, t=-1, +1, +5, +21)
│   ├── event_study.py          # Market model regression, AR, CAR, t-statistics, p-values
│   ├── stock_selection.py      # Quantitative sensitivity ranking across 200+ listed equities
│   ├── news/                   # News collection engine (RSS, scraping, deduplication, NLP)
│   ├── market/                 # CSE live/delayed data provider & fallback
│   ├── ml/                     # ML training, evaluation, SHAP explainability, similar events
│   └── database.py             # SQLite operational persistence
├── views/                      # Streamlit application views (10 interactive pages)
├── models/                     # Saved joblib pipelines and models
├── reports/                    # Quality audits, evaluation metrics, charts, screenshots
├── docs/                       # Academic thesis report (DOCX), PPTX, Viva Q&A
├── tests/                      # Automated test suite (Pytest)
├── app.py                      # Main Streamlit web application entry point
├── pipeline.py                 # End-to-end reproducible CLI pipeline
└── README.md                   # Comprehensive project guide
```

### Phase 04: Historical Stock Data Preprocessing
- Process all available CSE share price lists (1991–2025).
- Unified schema:
  - `date`, `stock_symbol`, `company_name`, `sector`, `open_price`, `high_price`, `low_price`, `close_price`, `adjusted_close_price`, `trading_volume`, `turnover`, `market_capitalization`.
- Extraction of ASPI and S&P SL20 / Milanka historical benchmarks from `07Market Indices - Daily.xls`.
- Save clean Parquet dataset: `data/processed/cleaned_stock_data.parquet`.

### Phase 05: Political Event Preprocessing
- Combine and clean `Government_Policies.csv`, `Elections.csv`, and `Master_Events.csv`.
- Standardize into:
  - `GOVERNMENT_POLICY`: Fiscal, monetary, tax, regulatory, import/export restrictions.
  - `POLITICAL_ARREST`: Arrests, remands, court trials of high-profile political figures.
  - `ELECTION`: Presidential, parliamentary, local council, dissolutions, results.
- Retain exact sources, Hansard, Gazette, CBSL reports, BBC/Daily Mirror references.
- Output: `data/processed/cleaned_political_events.parquet`.

### Phase 06 & 07: Trading Calendar Alignment & Event Study Methodology
- Trading day mapping: Map weekend/holiday announcements to next CSE trading session $t=0$.
- Pre-event baseline: $t=-1$.
- Market Model estimation:
  $$R_{it} = \alpha_i + \beta_i R_{mt} + \epsilon_{it}$$
  Estimated over $t \in [-120, -21]$.
- Abnormal Returns (AR) & Cumulative Abnormal Returns (CAR):
  $$AR_{it} = R_{it} - (\hat{\alpha}_i + \hat{\beta}_i R_{mt})$$
  $$CAR_i(t_1, t_2) = \sum_{t=t_1}^{t_2} AR_{it}$$
- Window horizons: $[-1, +1]$, $[0, +1]$, $[0, +5]$, $[0, +21]$, $[-5, +5]$.

### Phase 08: Scientific Top 20 Stock Selection
- Establish quantitative Composite Sensitivity Score ($CSS_i$):
  $$CSS_i = w_{policy} \cdot S_{i, policy} + w_{arrest} \cdot S_{i, arrest} + w_{election} \cdot S_{i, election}$$
  where $S_{i, c} = \frac{|\overline{CAR}_{i, c}|}{\sigma_{normal, i}} \times \sqrt{N_{events, c}}$.
- Filters: Minimum trading liquidity (>50% trading days), non-penny stock, data availability across event window.
- Select Top 20 sensitive CSE stocks objectively from training partition.

### Phase 09: Master Research Excel Workbook
- 20 comprehensive worksheets generated via `openpyxl` with conditional formatting, frozen panes, and formulas.

### Phase 10 & 11: Real News Collection & NLP Classification
- Multi-source scraper: RSS feeds and permitted news listing extraction for Daily Mirror, Daily FT, Ada Derana, EconomyNext, Newsfirst, CBSL, Elections Commission, News.lk.
- NLP pipeline: Sri Lanka relevance filter + multi-class classifier (Government Policy, Political Arrest, Election, Other).

### Phase 12, 13 & 14: Market Integration & Feature Engineering
- Feature matrix construction:
  - Technical: SMA(5, 20), RSI(14), MACD, Volatility(20), Volume ratio.
  - Event: Category dummy, Subcategory dummy, Historical sensitivity, Days since last event.
- Horizons: 1 trading session, 5 trading sessions, 21 trading sessions.

### Phase 15, 16 & 17: Machine Learning Modeling & Evaluation
- Baseline models: Zero-return, Historical mean, Linear/Logistic regression.
- Advanced ML models: Random Forest, XGBoost with hyperparameter tuning.
- Chronological validation: 70% Train, 15% Validation, 15% Out-of-sample Test.
- Ablation experiments: Market-only vs. Market + Political News.

### Phase 18, 19 & 20: Prediction Engine, Explainability & Tracking
- Conditional forecast engine with prediction interval estimation.
- SHAP TreeExplainer integration for local feature attribution.
- K-Nearest Neighbors contextual event similarity retrieval.
- SQLite prediction audit trail.

### Phase 21: Streamlit Research Dashboard
- 10 full pages covering Overview, Live News, Top 20 Stocks, Stock Analysis, News Prediction, Historical Events, Prediction Tracker, Model Performance, Research Methodology, Downloads.

### Phase 22, 23, 24, 25: Verification, Testing & Academic Documentation
- Pytest automated test suite.
- Academic Research Report in DOCX (49 sections).
- PowerPoint Presentation (`.pptx`) with 30 slides.
- Technical documentation, user guide, and 40+ viva examination Q&As.
