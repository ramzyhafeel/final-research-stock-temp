"""
scripts/create_master_excel.py
Generates the comprehensive 20-worksheet Master Research Excel Workbook:
data/exports/CSE_Political_News_Master_Dataset.xlsx
"""

from pathlib import Path
from datetime import datetime
import pandas as pd
import numpy as np
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

WORKSPACE_DIR = Path(__file__).resolve().parent.parent
EXPORTS_DIR = WORKSPACE_DIR / "data" / "exports"
PROCESSED_DIR = WORKSPACE_DIR / "data" / "processed"
REPORTS_DIR = WORKSPACE_DIR / "reports"

EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
MASTER_FILE = EXPORTS_DIR / "CSE_Political_News_Master_Dataset.xlsx"

def format_sheet_header(ws, title: str):
    header_fill = PatternFill(start_color="1A365D", end_color="1A365D", fill_type="solid")
    header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    for cell in ws[1]:
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.row_dimensions[1].height = 28
    ws.freeze_panes = "A2"

def auto_fit_columns(ws, max_width=45):
    for col in ws.columns:
        col_letter = get_column_letter(col[0].column)
        max_len = 0
        for cell in col:
            val_str = str(cell.value or "")
            if len(val_str) > max_len:
                max_len = len(val_str)
        ws.column_dimensions[col_letter].width = min(max(max_len + 3, 12), max_width)

def generate_master_excel():
    print(f"Creating Master Research Excel Workbook: {MASTER_FILE}...")
    wb = openpyxl.Workbook()
    # Remove default sheet
    wb.remove(wb.active)

    # 1. Research_Overview
    ws_ov = wb.create_sheet("Research_Overview")
    overview_data = [
        ["Project Title", "News-Driven Stock Market Prediction Using Machine Learning"],
        ["Subtitle", "An Analysis of Government Policy Changes, Political Arrests and Elections in Sri Lanka"],
        ["Target Market", "Colombo Stock Exchange (CSE)"],
        ["Historical Study Period", "2000 – 2025"],
        ["Selected Sensitive Equities", "Top 20 Scientifically Selected Stocks across GICS Sectors"],
        ["Political Event Categories", "Government Policy Decisions (66), Political Arrests (34), Elections (41)"],
        ["Total Historical Events", "141 Verified Political Events"],
        ["Benchmark Index", "All Share Price Index (ASPI) - Official Daily CSE Records"],
        ["Primary Methodologies", "Event Study Methodology (Market Model), Walk-Forward Chronological ML Validation"],
        ["Prediction Horizons", "1 Trading Session, 5 Trading Sessions, 21 Trading Sessions"],
        ["ML Models Compared", "Zero-Return Baseline, Historical Mean, Linear Regression, Random Forest, XGBoost"],
        ["Live News Collector", "Multi-Source RSS & Permitted Scraper (Daily Mirror, FT, Derana, EconomyNext, CBSL)"],
        ["Author / Affiliation", "Academic Research Team"],
        ["Report Generation Date", datetime.now().strftime("%Y-%m-%d %H:%M:%S")]
    ]
    for r in overview_data:
        ws_ov.append(r)
    format_sheet_header(ws_ov, "Research Overview")
    auto_fit_columns(ws_ov)

    # Helper to append DataFrame as sheet
    def add_df_sheet(sheet_name: str, df: pd.DataFrame, max_rows: int = 5000):
        ws = wb.create_sheet(sheet_name)
        df_sub = df.head(max_rows)
        ws.append(list(df_sub.columns))
        for row in df_sub.itertuples(index=False):
            ws.append([None if pd.isna(x) else x for x in row])
        format_sheet_header(ws, sheet_name)
        auto_fit_columns(ws)

    # 2. Top_20_Stocks
    top20_file = EXPORTS_DIR / "Top_20_Selected_Stocks.xlsx"
    if top20_file.exists():
        df_top20 = pd.read_excel(top20_file)
        add_df_sheet("Top_20_Stocks", df_top20)

    # 3. All_Stock_Rankings
    rank_file = REPORTS_DIR / "All_Stock_Rankings.xlsx"
    if rank_file.exists():
        df_rank = pd.read_excel(rank_file)
        add_df_sheet("All_Stock_Rankings", df_rank)

    # 4. Historical_Stock_Prices (Sample of selected stocks)
    stock_p = PROCESSED_DIR / "cleaned_stock_data.parquet"
    if stock_p.exists():
        df_stk = pd.read_parquet(stock_p)
        add_df_sheet("Historical_Stock_Prices", df_stk.sample(min(3000, len(df_stk)), random_state=42))

    # 5, 6, 7, 8. Events
    ev_p = PROCESSED_DIR / "cleaned_political_events.parquet"
    if ev_p.exists():
        df_ev = pd.read_parquet(ev_p)
        add_df_sheet("Combined_Events", df_ev)
        add_df_sheet("Government_Policies", df_ev[df_ev["event_category"] == "GOVERNMENT_POLICY"])
        add_df_sheet("Political_Arrests", df_ev[df_ev["event_category"] == "POLITICAL_ARREST"])
        add_df_sheet("Elections", df_ev[df_ev["event_category"] == "ELECTION"])

    # 9. Event_Stock_Impact & 10. Abnormal_Returns
    impact_p = PROCESSED_DIR / "event_stock_impact.parquet"
    if impact_p.exists():
        df_imp = pd.read_parquet(impact_p)
        add_df_sheet("Event_Stock_Impact", df_imp.head(3000))
        add_df_sheet("Abnormal_Returns", df_imp[["stock_symbol", "event_id", "event_date", "event_category", "car_0_1_pct", "car_0_5_pct", "car_0_21_pct", "beta", "normal_volatility"]].head(3000))

    # 11. Statistical_Analysis
    stat_file = REPORTS_DIR / "Event_Study_Results.xlsx"
    if stat_file.exists():
        try:
            df_stat = pd.read_excel(stat_file, sheet_name="Category_Impact_Summary")
            add_df_sheet("Statistical_Analysis", df_stat)
        except Exception:
            pass

    # 12. Historical_News
    if ev_p.exists():
        add_df_sheet("Historical_News", df_ev[["event_id", "event_date", "event_category", "event_title", "source_name", "source_url"]])

    # 13. Collected_News & 14. News_Classification
    news_ver = REPORTS_DIR / "News_Source_Verification.xlsx"
    if news_ver.exists():
        try:
            df_arts = pd.read_excel(news_ver, sheet_name="Collected_Articles")
            add_df_sheet("Collected_News", df_arts.head(1000))
            add_df_sheet("News_Classification", df_arts[["article_id", "title", "source_name", "event_category", "event_subcategory", "classification_score"]].head(1000))
        except Exception:
            pass

    # 15. Model_Performance
    m_comp = REPORTS_DIR / "evaluation" / "Model_Comparison.xlsx"
    if m_comp.exists():
        df_mc = pd.read_excel(m_comp)
        add_df_sheet("Model_Performance", df_mc)

    # 16. Predictions & 17. Prediction_Tracking
    t_pred = REPORTS_DIR / "evaluation" / "Test_Predictions.parquet"
    if t_pred.exists():
        df_tp = pd.read_parquet(t_pred)
        add_df_sheet("Predictions", df_tp.head(2000))
        add_df_sheet("Prediction_Tracking", df_tp.head(2000))

    # 18. Data_Quality
    q_file = REPORTS_DIR / "Data_Quality_Report.xlsx"
    if q_file.exists():
        df_q = pd.read_excel(q_file)
        add_df_sheet("Data_Quality", df_q)

    # 19. Data_Dictionary
    dict_file = REPORTS_DIR / "Feature_Dictionary.xlsx"
    if dict_file.exists():
        df_d = pd.read_excel(dict_file)
        add_df_sheet("Data_Dictionary", df_d)

    # 20. Source_References
    if ev_p.exists():
        add_df_sheet("Source_References", df_ev[["event_id", "event_date", "event_title", "source_name", "source_url", "secondary_source_name", "secondary_source_url"]])

    wb.save(MASTER_FILE)
    print(f"Master Research Excel Workbook successfully saved: {MASTER_FILE} ({len(wb.sheetnames)} worksheets)")
    return MASTER_FILE

if __name__ == "__main__":
    generate_master_excel()
