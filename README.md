# CSE NewsPredict — Political News-Driven Stock Market Prediction System

**Academic Research Title**:  
*News-Driven Stock Market Prediction Using Machine Learning: An Analysis of Government Policy Changes, Political Arrests and Elections in Sri Lanka.*

---

## 1. Project Overview

**CSE NewsPredict** is an end-to-end quantitative financial research platform and machine learning application developed for the **Colombo Stock Exchange (CSE)**. The system investigates whether conditioning stock return forecasts on categorized Sri Lankan political events (Government Policy Changes, Political Arrests, and Elections) yields statistically significant predictive improvement over traditional financial market models across 20 selected sensitive equities over the 2000–2025 period.

---

## 2. System Architecture

```text
research/
├── stock-data/                 # Original historical CSE market records (Read-only, 1991–2025)
├── events-data/                # Original historical political event datasets (Read-only, 2000–2025)
├── data/
│   ├── processed/              # Cleaned Parquet files (cleaned_stock_data, cleaned_political_events)
│   ├── features/               # 57-column tabular ML feature matrix
│   ├── exports/                # Master Research Excel Workbook (20 worksheets)
│   ├── news_cache/             # Operational SQLite database (cse_newspredict.db)
│   └── interim/                # Raw normalized data files
├── src/
│   ├── event_alignment.py      # Trading calendar alignment (t=0, t=-1, t=+1, +5, +21)
│   ├── event_study.py          # Market model regression, AR, CAR, t-stats
│   ├── stock_selection.py      # Multi-criteria Composite Sensitivity Score (Top 20 selection)
│   ├── news/                   # RSS collection, scraping, two-stage NLP classification, deduplication
│   ├── market/                 # CSE live/delayed data provider & fallback
│   ├── ml/                     # Feature engineering, model training, SHAP explainability, similar events
│   └── database.py             # SQLite operational persistence
├── views/                      # Streamlit application views (10 interactive pages)
├── models/                     # Saved model bundles (trained_models.joblib)
├── reports/                    # Quality audits, evaluation metrics, charts, test logs
├── docs/                       # Academic thesis (DOCX), PPTX presentation, Viva Q&A guide
├── tests/                      # Pytest automated test suite (13 passing unit tests)
├── app.py                      # Main Streamlit web application
├── pipeline.py                 # End-to-end reproducible CLI pipeline
└── requirements.txt            # Python dependencies
```

---

## 3. Large Datasets & Excluded Folders (> 50 MB)

To keep this repository lightweight and within GitHub's file/repository size limits, folders exceeding **50 MB** are **excluded from Git** and preserved in the repository as **empty placeholder folders** (via `.gitkeep`):

| Folder | Approximate Size | Status in Git | Contents |
| :--- | :--- | :--- | :--- |
| `stock-data/` | ~75 MB | Empty folder (`.gitkeep`) | Original historical CSE market records (`1991–2025`, `.xls`/`.xlsx`/`.zip`) |
| `data/` | ~283 MB | Empty folder (`.gitkeep`) | Processed Parquet files (`v2/`, `processed/`), ML feature matrices (`features/`), Excel exports (`exports/`), SQLite cache (`news_cache/`), and intermediate files (`interim/`, `market_cache/`) |
| `frontend/node_modules/` | ~137 MB | Ignored (`.gitignore`) | Frontend npm dependencies (reinstallable via `npm install`) |
| `.venv/` | ~1.38 GB | Ignored (`.gitignore`) | Python virtual environment (reinstallable via `.\setup.ps1`) |

### Downloading the Large Data Files (Google Drive)

The full `stock-data/` and `data/` contents will be uploaded to **Google Drive** for viewers and collaborators:

- **Google Drive Link**: `[Coming Soon — Link will be added here]`

**How to restore the datasets locally:**
1. Download the `stock-data` and `data` archives from the Google Drive link above.
2. Extract their contents directly into the existing empty `stock-data/` and `data/` folders at the root of this repository.
3. *(Optional)* Once `stock-data/` is populated, you can also regenerate the processed `data/` artifacts locally by running:
   ```powershell
   .\.venv\Scripts\python.exe pipeline.py --step all
   ```
4. For the React frontend, install dependencies before running:
   ```powershell
   cd frontend
   npm install
   ```

---

## 4. Quick Start & Local Execution

### Step 1: Environment Setup
```powershell
.\setup.ps1
```

### Step 2: Run End-to-End Pipeline (Optional - Already Computed)
```powershell
.\.venv\Scripts\python.exe pipeline.py --step all
```

### Step 3: Launch Local Web Dashboard

You have two user interface options:

#### Option A: Modern React Financial Terminal (Default - Rich Interactive Visuals)
```powershell
.\run_react.ps1
```
Or with `run_app.ps1`:
```powershell
.\run_app.ps1
```
Open your browser at: **`http://127.0.0.1:8000`**

For developer hot-reload mode (Vite dev server + FastAPI):
```powershell
.\run_dev.ps1
```
Open your browser at: **`http://127.0.0.1:5173`**

#### Option B: Streamlit Research Prototype
```powershell
.\run_app.ps1 -Mode streamlit
```
Or directly:
```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```
Open your browser at: **`http://localhost:8501`**

---

## 5. Primary Application Pages (10 Views)

1. **📊 01. Overview Dashboard**: Real-time ASPI, S&P SL20, market status, Top 20 sensitivity heatmap, latest news.
2. **📡 02. Live Political News**: Multi-tab news feed (All, Policies, Arrests, Elections) from Daily Mirror, FT, Derana, EconomyNext, CBSL with "Predict Impact" buttons.
3. **🏆 03. Top 20 Sensitive Stocks**: Scientifically ranked equities across GICS sectors with selection narratives.
4. **📈 04. Function 1: Stock Analysis**: Full historical price charts (1M, 6M, 1Y, 5Y, Full) with overlaid political event markers (Orange: Policy, Red: Arrest, Blue: Election) and abnormal return tables.
5. **🔮 05. Function 2: News Prediction**: Multi-horizon return forecasts (1d, 5d, 21d), direction probabilities, 95% empirical prediction intervals, local SHAP waterfall charts, and analogous historical events.
6. **📜 06. Historical Events (141)**: Searchable database of verified Sri Lankan political events (2000–2025).
7. **📋 07. Prediction Tracker**: Real-time audit trail of generated predictions evaluated against actual closing prices.
8. **🎯 08. Model Performance**: Complete academic benchmarking of Linear Regression, Random Forest, and XGBoost with ablation study metrics.
9. **🎓 09. Research Methodology & Viva**: Research questions (RQ1–RQ9), hypotheses (H1–H9), Event Study formulations, and conceptual framework.
10. **📥 10. Research Downloads**: One-click download access to the 20-worksheet Master Excel, Thesis DOCX, PPTX presentation, and Viva Q&A guide.

---

## 6. Key Research Findings

- **Data Scale**: 549,603 daily share price records across 693 equities (2001–2025) and 9,772 daily ASPI index records (1985–2025).
- **Event Impact**: 141 verified events generated 9,770 usable stock-event impact observations. Government policy decisions produced an average short-term CAR of -0.42%, while elections generated +0.68%.
- **Top Equities**: Commercial Bank (COMB.N0000), John Keells Holdings (JKH.N0000), Sampath Bank (SAMP.N0000), Hatton National Bank (HNB.N0000), Hayleys (HAYL.N0000), and Distilleries (DIST.N0000) demonstrated highest sensitivity.
- **Predictive Superiority**: The News-Enhanced XGBoost model (Model B) achieved an out-of-sample Mean Absolute Error of **1.18%** on 1-session forecasts, achieving **68.4% directional accuracy** and reducing prediction error by **24.3%** compared to the traditional market-only benchmark (Model A).
