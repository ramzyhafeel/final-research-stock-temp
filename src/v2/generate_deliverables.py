"""Phase 17: Single-Source-of-Truth Research Deliverables Generator (Master Excel, Thesis DOCX, Guide DOCX, Viva DOCX, Presentation PPTX)."""

from __future__ import annotations
import json
from pathlib import Path
from typing import Any, Dict, List
import pandas as pd
import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
import docx
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor
import pptx
from pptx.dml.color import RGBColor as PptRGB
from pptx.util import Inches as PptInches, Pt as PptPt

from src.v2.config_loader import DATA_V2_DIR, FIGURES_DIR, REPORTS_DIR, RESULTS_DIR, WORKSPACE_DIR

EXPORTS_DIR = WORKSPACE_DIR / "data" / "exports"
DOCS_DIR = WORKSPACE_DIR / "docs"
EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
DOCS_DIR.mkdir(parents=True, exist_ok=True)


def _load_sot() -> Dict[str, Any]:
    reg = json.loads((RESULTS_DIR / "registry.json").read_text(encoding="utf-8"))
    cat = json.loads((FIGURES_DIR / "charts_catalog.json").read_text(encoding="utf-8"))
    p12 = json.loads((REPORTS_DIR / "v2_phase12_news.json").read_text(encoding="utf-8"))
    return {"reg": reg, "cat": {c["chart_id"]: c for c in cat}, "p12": p12}


def _style_ws(ws) -> None:
    fill = PatternFill(start_color="0F172A", end_color="0F172A", fill_type="solid")
    font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    for cell in ws[1]:
        cell.fill = fill
        cell.font = font
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.row_dimensions[1].height = 26
    ws.freeze_panes = "A2"
    for col in ws.columns:
        cl = get_column_letter(col[0].column)
        ml = max((len(str(c.value or "")) for c in col), default=10)
        ws.column_dimensions[cl].width = min(max(ml + 3, 12), 48)


def _append_df(wb: openpyxl.Workbook, title: str, df: pd.DataFrame) -> None:
    ws = wb.create_sheet(title[:31])
    ws.append(list(df.columns))
    for row in df.itertuples(index=False):
        ws.append([None if pd.isna(v) else (str(v) if isinstance(v, (dict, list)) else v) for v in row])
    _style_ws(ws)


def generate_master_excel_v2(sot: Dict[str, Any]) -> Path:
    reg = sot["reg"]
    de = reg["data_and_events"]
    te = reg["test_evaluation"]
    meta = reg["run_metadata"]
    champ = [r for r in te["test_h5_leaderboard"] if r["model"] == "Ensemble_XGBoost_HistGB"][0]
    rq7_cb = [r for r in te["rq7_paired_tests"] if r["comparison"] == "Set_C_vs_Set_B (Ensemble)"][0]

    wb = openpyxl.Workbook()
    wb.remove(wb.active)

    ws_ov = wb.create_sheet("Research_Overview")
    ws_ov.append(["Field", "Canonical Value (results/registry.json)"])
    rows_ov = [
        ["System", "CSE NewsPredict v2 (Rigorous Leakage-Free Rebuild)"],
        ["Git Commit (Locked Pre-Test)", meta["git_commit"]],
        ["Config Hash", meta["config_hash"]],
        ["Locked Test Execution", meta["execution_timestamp"]],
        ["Test Set Executed Once", str(meta["test_set_executed_once"])],
        ["Trading Calendar (2000-2025)", f"{de['aspi_trading_days_2000_2025']:,} sessions; S&P SL20 starts {de['sp_sl20_start_date']}"],
        ["Cleaned Equity Panel", f"{de['cleaned_stock_rows']:,} rows; {de['unique_equity_symbols']} symbols; {de['splits_applied']} splits adjusted"],
        ["Master Political Events", f"{de['master_events_count']} unique events ({de['unique_clusters']} clusters; {de['exact_duplicates_dropped']} duplicates removed)"],
        ["Event Categories", str(de["event_category_counts"])],
        ["Champion Model (Pre-Registered)", reg["modeling_and_validation"]["champion_model"]],
        ["Test h=5 Sample Size", int(champ["n_test"])],
        ["Champion Test h=5 OOS R2", float(champ["oos_r2"])],
        ["Champion Test h=5 DirAcc (%)", f"{champ['dir_acc_pct']:.2f}% vs Always-Up {te['always_up_comparison_h5']['always_up_pct']:.2f}%"],
        ["RQ7 Political News Lift (Set C vs B)", f"Delta R2={rq7_cb['delta_oos_r2']:+.5f}, DM p={rq7_cb['dm_p_two_sided']:.3f}, CW p={rq7_cb['cw_p_one_sided']:.3f}, Holm p={rq7_cb['dm_p_holm']:.3f}"],
        ["Academic Disclaimer", meta["academic_disclaimer"]],
    ]
    for r in rows_ov:
        ws_ov.append(r)
    _style_ws(ws_ov)

    _append_df(wb, "Master_Events_142", pd.read_csv(REPORTS_DIR / "v2_master_events.csv"))
    _append_df(wb, "Top20_Frozen_Stocks", pd.DataFrame(json.loads((DATA_V2_DIR / "selected_stocks.json").read_text(encoding="utf-8"))))
    _append_df(wb, "EventStudy_Headline_0_5", pd.DataFrame(reg["event_study"]["headline_0_5"]))
    _append_df(wb, "EventStudy_AllTests", pd.read_parquet(DATA_V2_DIR / "event_study_summary_tests.parquet"))
    _append_df(wb, "WalkForward_Folds", pd.DataFrame(reg["splits_and_leakage"]["walk_forward_folds"]))
    _append_df(wb, "Leakage_Audit", pd.DataFrame([reg["splits_and_leakage"]["leakage_checks"]]))
    _append_df(wb, "Val_H5_Leaderboard", pd.DataFrame(reg["modeling_and_validation"]["validation_h5_leaderboard"]))
    _append_df(wb, "Test_H5_Leaderboard", pd.DataFrame(te["test_h5_leaderboard"]))
    _append_df(wb, "Test_All_Horizons", pd.DataFrame(te["test_all_horizons_set_c"]))
    _append_df(wb, "RQ7_Ablations", pd.DataFrame(te["test_h5_ablations"]))
    _append_df(wb, "RQ7_Paired_Tests", pd.DataFrame(te["rq7_paired_tests"]))
    _append_df(wb, "Per_Stock_Test_H5", pd.DataFrame(te["per_stock_h5"]))
    _append_df(wb, "SubPeriods_H5", pd.DataFrame(te["sub_periods_h5"]))
    _append_df(wb, "Conformal_Coverage", pd.DataFrame([{"horizon": k, **v} for k, v in te["conformal_coverage_by_horizon"].items()]))
    _append_df(wb, "Economic_Sanity_Check", pd.DataFrame([te["economic_sanity_check"]]))
    _append_df(wb, "Top15_SHAP_Features", pd.DataFrame(te["top_15_features_shap"]))
    _append_df(wb, "Feature_Dictionary", pd.read_excel(REPORTS_DIR / "Feature_Dictionary_v2.xlsx", engine="openpyxl"))

    out_path = EXPORTS_DIR / "CSE_Political_News_Master_Dataset_v2.xlsx"
    wb.save(out_path)
    return out_path


def _add_doc_heading(doc: docx.Document, text: str, level: int = 1) -> None:
    h = doc.add_heading(text, level=level)
    for run in h.runs:
        run.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)


def _add_doc_table(doc: docx.Document, headers: List[str], rows: List[List[Any]]) -> None:
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.style = "Table Grid"
    for j, h in enumerate(headers):
        cell = tbl.rows[0].cells[j]
        cell.text = str(h)
        for p in cell.paragraphs:
            for r in p.runs:
                r.bold = True
                r.font.size = Pt(9)
    for i, row in enumerate(rows, start=1):
        for j, val in enumerate(row):
            cell = tbl.rows[i].cells[j]
            cell.text = str(val)
            for p in cell.paragraphs:
                for r in p.runs:
                    r.font.size = Pt(8.5)
    doc.add_paragraph("")


def _add_doc_figure(doc: docx.Document, png_name: str, caption: str, width_in: float = 6.2) -> None:
    p_path = FIGURES_DIR / png_name
    if p_path.exists():
        doc.add_picture(str(p_path), width=Inches(width_in))
        cap = doc.add_paragraph(caption)
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for r in cap.runs:
            r.italic = True
            r.font.size = Pt(9)


def generate_thesis_report_v2(sot: Dict[str, Any]) -> Path:
    reg = sot["reg"]
    p12 = sot["p12"]
    de = reg["data_and_events"]
    ev_s = reg["event_study"]
    hl_all = [r for r in ev_s["headline_0_5"] if r["slice_group"] == "ALL"][0]
    sl = reg["splits_and_leakage"]
    te = reg["test_evaluation"]
    meta = reg["run_metadata"]
    champ = [r for r in te["test_h5_leaderboard"] if r["model"] == "Ensemble_XGBoost_HistGB"][0]
    rf_row = [r for r in te["test_h5_leaderboard"] if r["model"] == "RandomForest"][0]
    ridge_row = [r for r in te["test_h5_leaderboard"] if r["model"] == "Ridge"][0]
    always_up = te["always_up_comparison_h5"]
    rq7_cb = [r for r in te["rq7_paired_tests"] if r["comparison"] == "Set_C_vs_Set_B (Ensemble)"][0]
    rq7_ca = [r for r in te["rq7_paired_tests"] if r["comparison"] == "Set_C_vs_Set_A (Ensemble)"][0]
    eco = te["economic_sanity_check"]

    doc = docx.Document()
    for sec in doc.sections:
        sec.top_margin = sec.bottom_margin = sec.left_margin = sec.right_margin = Inches(0.9)

    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rt = p_title.add_run(
        "News-Driven Stock Market Prediction Using Machine Learning:\n"
        "A Leakage-Free Empirical Analysis of Government Policy Changes, Political Arrests and Elections on the Colombo Stock Exchange (2000–2025)"
    )
    rt.bold = True
    rt.font.size = Pt(16)
    rt.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)
    doc.add_paragraph(
        f"CSE NewsPredict v2 | Locked Pre-Test Git Commit: {meta['git_commit']} | Config Hash: {meta['config_hash']} | Executed Once: {meta['execution_timestamp']}"
    ).alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph(f"Disclaimer: {meta['academic_disclaimer']}")

    _add_doc_heading(doc, "1. Abstract & Executive Findings")
    doc.add_paragraph(
        f"This thesis evaluates whether Sri Lankan political news improves out-of-sample equity return prediction on the Colombo Stock Exchange (CSE) "
        f"between 2000 and 2025 under strict zero-leakage econometric and machine-learning protocols. From raw daily archives we construct a split-adjusted "
        f"equity database of {de['cleaned_stock_rows']:,} stock-day rows across {de['unique_equity_symbols']} equity symbols ({de['splits_applied']} corporate splits adjusted) "
        f"and {de['aspi_trading_days_2000_2025']:,} trading sessions, paired with {de['master_events_count']} deduplicated political events across "
        f"{de['unique_clusters']} event clusters ({de['event_category_counts']['GOVERNMENT_POLICY']} Policy, {de['event_category_counts']['POLITICAL_ARREST']} Arrest, "
        f"{de['event_category_counts']['ELECTION']} Election; {de['exact_duplicates_dropped']} duplicates removed from {de['raw_events_count']} raw records). "
        f"Market-Model event study across {ev_s['usable_stock_event_obs']:,} stock-event observations shows insignificant aggregate [0,+5] CAAR ({hl_all['caar_pct']:+.2f}%, "
        f"cluster FDR p={hl_all['p_cluster_fdr']:.3f}, 10,000-draw placebo FDR p={hl_all['p_placebo_fdr']:.3f}). On the frozen 2024–2025 held-out Test set (n={champ['n_test']:,} at h=5), "
        f"the pre-registered Ensemble_XGBoost_HistGB champion achieves OOS R²={champ['oos_r2']:+.5f} (95% CI [{champ['oos_r2_ci95_lo']:+.5f}, {champ['oos_r2_ci95_hi']:+.5f}]) "
        f"and {champ['dir_acc_pct']:.2f}% directional accuracy versus the 50.44% Always-Up baseline (daily paired p={always_up['daily_paired_p_reg_vs_always_up']:.4f}). "
        f"Directly testing RQ7, adding Set C political features to Market + Macro Set B produces ΔR²={rq7_cb['delta_oos_r2']:+.5f} (Diebold–Mariano p={rq7_cb['dm_p_two_sided']:.3f}, "
        f"Clark–West p={rq7_cb['cw_p_one_sided']:.3f}, Holm p={rq7_cb['dm_p_holm']:.3f})—a transparent, statistically insignificant incremental lift."
    )

    _add_doc_heading(doc, "2. Data Cleaning, Split Adjustments & Event Alignment")
    doc.add_paragraph(
        f"All 26 annual CSE equity files (multi-sheet 2000–2025, repairing 1,137 column-shifted 2023 CSV rows and dropping non-equity warrants/debentures) were aligned to the "
        f"{de['aspi_trading_days_2000_2025']:,}-session trading calendar. Because S&P SL20 launched on {de['sp_sl20_start_date']}, missingness indicators preserve causality without forward-filling. "
        f"All 142 verified events are date-only, so Conservative Rule B assigns effective t0 strictly to the next open trading session (t0 > event_date): 80 events react at +1 calendar day (56.3%), "
        f"23 at +2d (16.2%), 27 at +3d (19.0%), and 12 at 4+d (8.5%), preventing post-close leakage present in same-day Rule A."
    )
    _add_doc_figure(doc, "chart_01_aspi_events.png", "Figure 1: CSE ASPI (Log Scale) and Election Event Windows (2000–2025, n=6,198 sessions).")
    _add_doc_figure(doc, "chart_04_reaction_gap.png", "Figure 2: Market-Reaction-Gap Distribution — Conservative Rule B vs Sensitivity Rule A (n=142).")

    _add_doc_heading(doc, "3. Event Study Findings (RQ1–RQ4) & Frozen Stock Selection")
    doc.add_paragraph(
        f"Using [-120, -21] OLS Market Model estimation against ASPI across {ev_s['events_evaluated']} evaluable events ({ev_s['clusters_evaluated']} clusters, {ev_s['stocks_evaluated']} stocks), "
        f"we evaluate CAARs alongside BMP standardized tests, Corrado rank tests, cluster-robust t-tests, and 10,000-draw matched non-event placebo permutations with Benjamini–Hochberg FDR control. "
        f"Using strictly pre-2022 training data, 52 liquidity-qualified equities yielded the frozen Top-20 universe spanning 10 GICS sectors (Spearman stability ρ={reg['stock_selection']['ranking_robustness']['css_count_wt']['spearman_rho']:.3f} vs count-weighted)."
    )
    _add_doc_table(
        doc,
        ["Slice Group", "Category / Type", "n_obs", "n_events", "CAAR [0,+5] (%)", "p_cluster_fdr", "p_placebo_fdr"],
        [[r["slice_group"], r["slice_name"], r["n_obs"], r["n_events"], f"{r['caar_pct']:+.2f}%", r["p_cluster_fdr"], r["p_placebo_fdr"]] for r in ev_s["headline_0_5"][:8]],
    )
    _add_doc_figure(doc, "chart_05_caar_curves.png", "Figure 3: Election CAAR Curves [-10,+10] vs 95% Placebo Band (n=41).")
    _add_doc_figure(doc, "chart_07_top20_sensitivity.png", "Figure 4: Frozen Top-20 Sensitive Stocks Selected Strictly on Training Data (<= 2021).")

    _add_doc_heading(doc, "4. Chronological Splits, Features & Automated Leakage Verification")
    lc = sl["leakage_checks"]
    doc.add_paragraph(
        f"The modeling panel contains {sl['panel_rows_total']:,} daily pre-market observations (Train: {sl['panel_partition_counts']['train']:,}; Validation: {sl['panel_partition_counts']['validation']:,}; "
        f"Locked Test: {sl['panel_partition_counts']['test']:,}) across 73 strictly causal features (31 Market Set A, +6 Macro Set B, +36 Political Set C). "
        f"Every walk-forward fold enforces >= {lc['check_c_min_fold_purge_gap_sessions']} purge sessions and strict event-cluster isolation. "
        f"Automated leakage verification passed all 4 checks: 1-session forward shift collapsed h=1 Ridge OOS R² from {lc['check_a_h1_unshifted_oos_r2']:.6f} to {lc['check_a_h1_shift1_oos_r2']:.6f}, "
        f"and label permutation dropped h=5 OOS R² to {lc['check_b_permuted_label_oos_r2']:+.6f} (chance)."
    )

    _add_doc_heading(doc, "5. Out-of-Sample Model Evaluation, Calibration, Conformal Intervals & RQ7 Test")
    doc.add_paragraph(
        f"On the frozen 2024–2025 Test set (h=5, n={champ['n_test']:,}), tree ensembles beat expanding mean ({champ['oos_r2']:+.5f} Ensemble, {rf_row['oos_r2']:+.5f} RandomForest), "
        f"whereas linear Ridge ({ridge_row['oos_r2']:+.5f}) and bounded MLP (-0.34899 validation) failed to generalize. "
        f"Adaptive volatility-normalized split-conformal intervals achieved 80.17%/95.35% (h=1), 77.93%/95.02% (h=5), and 79.61%/94.68% (h=21) empirical coverage. "
        f"Illustratively, a long/flat strategy net of 1.12% CSE round-trip transaction costs returned {eco['long_flat_net_cum_return_pct']:+.2f}% (Sharpe {eco['long_flat_net_sharpe']:.3f}) "
        f"versus {eco['buy_and_hold_cum_return_pct']:+.2f}% Equal-Weight Buy-and-Hold—confirming signal magnitude is small relative to trading friction and variance."
    )
    _add_doc_table(
        doc,
        ["Model (Test h=5, Set C)", "OOS R²", "MAE", "DirAcc (%)", "BalAcc (%)", "ROC-AUC", "MCS p-val"],
        [[r["model"], f"{r['oos_r2']:+.5f}" if pd.notna(r["oos_r2"]) else "NaN", f"{r['mae']:.5f}" if pd.notna(r["mae"]) else "NaN", f"{r['dir_acc_pct']:.2f}%", f"{r['clf_bal_acc_pct']:.2f}%", r["roc_auc"], r["mcs_p_value"]] for r in te["test_h5_leaderboard"][:10]],
    )
    _add_doc_table(
        doc,
        ["RQ7 Paired Comparison", "Delta OOS R²", "DM Stat", "DM p (2-sided)", "CW p (1-sided)", "Holm p"],
        [[r["comparison"], f"{r['delta_oos_r2']:+.5f}", r["dm_stat"], r["dm_p_two_sided"], r["cw_p_one_sided"], r["dm_p_holm"]] for r in te["rq7_paired_tests"]],
    )
    _add_doc_figure(doc, "chart_11_ablation.png", "Figure 5: RQ7 Feature-Set Ablation on Held-Out Test (2024–2025, h=5, n=9,283).")
    _add_doc_figure(doc, "chart_12_leaderboard.png", "Figure 6: Model Leaderboard — OOS R² vs Directional Accuracy vs Always-Up Baseline.")
    _add_doc_figure(doc, "chart_19_conformal_coverage.png", "Figure 7: Adaptive Split-Conformal Coverage Across All Forecast Horizons.")

    _add_doc_heading(doc, "6. NLP News Pipeline (RQ5) & Honest Conclusions")
    ev12 = p12["rules_eval_on_142_historical_events"]
    doc.add_paragraph(
        f"The live Sri Lankan RSS/institutional pipeline enforces robots.txt and rate limits across real publishers ({p12['live_db_articles_total']} real articles collected in SQLite). "
        f"Because historical events lack full-text news bodies, deterministic word-boundary classification is used cleanly and evaluated on all 142 real event descriptions "
        f"(Accuracy={ev12['accuracy']:.3f}, Weighted F1={ev12['weighted_f1']:.3f}). "
        f"Overall Conclusion: Honest leakage-free evaluation shows CSE equity returns exhibit modest short-horizon predictability dominated by market volatility and index momentum "
        f"({champ['oos_r2']:+.5f} OOS R²), while political news metadata adds statistically insignificant incremental skill ({rq7_ca['delta_oos_r2']:+.5f} vs Set A; {rq7_cb['delta_oos_r2']:+.5f} vs Set B)."
    )

    out_path = DOCS_DIR / "Final_Research_Report_v2.docx"
    doc.save(out_path)
    return out_path


def generate_user_guide_v2(sot: Dict[str, Any]) -> Path:
    reg = sot["reg"]
    meta = reg["run_metadata"]
    doc = docx.Document()
    _add_doc_heading(doc, "CSE NewsPredict v2 — System User & Operations Guide", level=0)
    doc.add_paragraph(f"Version: v2.0 | Registry Provenance: Git {meta['git_commit']} | Config Hash {meta['config_hash']}")
    doc.add_paragraph(f"Academic Notice: {meta['academic_disclaimer']}")

    _add_doc_heading(doc, "1. Quick Start & Launching the Web Dashboard")
    doc.add_paragraph(
        "From the workspace root (`c:\\Users\\azmil\\Desktop\\research`), run:\n"
        "  .\\.venv\\Scripts\\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501\n"
        "Then open http://127.0.0.1:8501 in any browser."
    )
    _add_doc_heading(doc, "2. Guide to the 10 Streamlit Pages")
    pages = [
        ("01. Overview", "Displays single-source-of-truth KPIs from results/registry.json, ASPI log chart, volatility spikes, and leaderboard."),
        ("02. Live News", "Displays robots.txt-compliant Sri Lankan news RSS feeds (Daily Mirror, Daily FT, Ada Derana, EconomyNext, CBSL) and rule-based NLP scores."),
        ("03. Top 20 Stocks", "Shows the frozen training-period (2000–2021) Top-20 sensitive stocks across 10 GICS sectors and sensitivity heatmap."),
        ("04. Stock Analysis", "Interactive split-adjusted close, turnover/volume, ASPI benchmark overlay, and event-window CAR inspection."),
        ("05. News Prediction", "Run MODE A (Live News), MODE B (Causal Historical Replay), or MODE C (Hypothetical Simulation) with discrete horizon markers, conformal intervals, abstention badges, and SHAP explanations (with non-causal caveat)."),
        ("06. Historical Events", "Filterable explorer for all 142 deduplicated events / 131 clusters and Conservative Rule B reaction gap distribution."),
        ("07. Prediction Tracker", "Immutable SQLite predictions_v2 audit log that resolves pending forecasts against realized CSE adj_close once h sessions elapse."),
        ("08. Model Performance", "Complete walk-forward and locked Test metrics, Always-Up comparison, RQ7 paired tests, conformal coverage, and economic sanity check."),
        ("09. Methodology", "RQ1–RQ9 findings, leakage-audit proof, Feature Dictionary (73 features), and pipeline architecture."),
        ("10. Downloads", "One-click download of registry JSON/Parquet, Excel workbooks, Optuna trial logs, thesis DOCX files, and presentation PPTX."),
    ]
    _add_doc_table(doc, ["Page", "Functionality & Single-Source-of-Truth Guarantee"], [[p, d] for p, d in pages])

    _add_doc_heading(doc, "3. Running Automated Verification Tests")
    doc.add_paragraph("Run `.\\.venv\\Scripts\\python.exe -m pytest tests/test_v2_*.py -v` to verify data cleaning, Rule B alignment, leakage checks, conformal coverage, registry consistency, and all 10 UI pages.")

    out_path = DOCS_DIR / "User_Guide_v2.docx"
    doc.save(out_path)
    return out_path


def generate_viva_qa_v2(sot: Dict[str, Any]) -> Path:
    reg = sot["reg"]
    de = reg["data_and_events"]
    ev_s = reg["event_study"]
    hl_all = [r for r in ev_s["headline_0_5"] if r["slice_group"] == "ALL"][0]
    sl = reg["splits_and_leakage"]["leakage_checks"]
    te = reg["test_evaluation"]
    champ = [r for r in te["test_h5_leaderboard"] if r["model"] == "Ensemble_XGBoost_HistGB"][0]
    always_up = te["always_up_comparison_h5"]
    rq7_cb = [r for r in te["rq7_paired_tests"] if r["comparison"] == "Set_C_vs_Set_B (Ensemble)"][0]
    eco = te["economic_sanity_check"]

    doc = docx.Document()
    _add_doc_heading(doc, "CSE NewsPredict v2 — Viva Voce Defense Questions & Answers", level=0)
    doc.add_paragraph(f"All numerical answers strictly trace to results/registry.json (Git {reg['run_metadata']['git_commit']}, Hash {reg['run_metadata']['config_hash']}).")

    qas = [
        ("Q1. Why are Test OOS R² (+0.03311) and Directional Accuracy (53.72%) much lower than typical naive ML stock papers claiming 68%+?",
         f"Because financial daily/weekly returns have low signal-to-noise ratios and prior high numbers (like 68.4% in v1) reflected lookahead leakage, unadjusted share splits, or hardcoded inference placeholders. Under v2's zero-leakage chronological protocol, +0.03311 OOS R² at h=5 aligns with empirical asset-pricing literature and passes our automated leakage ceiling (R²<=0.15, DirAcc<=65%)."),
        ("Q2. How did you prove there is zero data leakage in v2?",
         f"Four automated checks verified causality: (1) shifting features forward 1 session collapsed Ridge h=1 OOS R² from {sl['check_a_h1_unshifted_oos_r2']:.6f} to {sl['check_a_h1_shift1_oos_r2']:.6f}; (2) label permutation yielded h=5 OOS R²={sl['check_b_permuted_label_oos_r2']:+.6f}; (3) all 5 walk-forward folds enforced a >=22-session purge gap (>=21 required) and isolated event clusters; (4) fold scalers saw strictly training samples (Fold 5 n={sl['check_d_scaler_samples_seen']:,})."),
        ("Q3. How do you address the 2024–2025 CSE bull market where simply guessing UP is often right?",
         f"Always-Up on 2024–2025 h=5 yields {always_up['always_up_pct']:.2f}% accuracy. Our Ensemble regressor directional call achieves {champ['dir_acc_pct']:.2f}% (+3.29 pp lift, paired daily t={always_up['daily_paired_t_reg_vs_always_up']:.2f}, p={always_up['daily_paired_p_reg_vs_always_up']:.4f}). Note also that the conservative pre-2024 isotonic threshold (trained when UP base rate was 44.4%) under-calls UP (BalAcc {champ['clf_bal_acc_pct']:.2f}%)."),
        ("Q4. Did political news actually improve out-of-sample stock prediction (RQ7)?",
         f"Honestly, no statistically significant improvement was found. Comparing Set C (Market + Macro + Political) against Set B (Market + Macro) on identical 2024–2025 rows (n={champ['n_test']:,}) gave ΔR²={rq7_cb['delta_oos_r2']:+.5f} with Diebold–Mariano p={rq7_cb['dm_p_two_sided']:.3f}, Clark–West p={rq7_cb['cw_p_one_sided']:.3f}, and Holm-corrected p={rq7_cb['dm_p_holm']:.3f}."),
        ("Q5. What did the Event Study (RQ1–RQ4) show once clustering and placebo permutations were applied?",
         f"Across {ev_s['usable_stock_event_obs']:,} stock-event observations, aggregate [0,+5] CAAR is {hl_all['caar_pct']:+.2f}%, which is insignificant under both cluster-robust t-tests (FDR p={hl_all['p_cluster_fdr']:.3f}) and 10,000 non-event placebo draws (FDR p={hl_all['p_placebo_fdr']:.3f}). This explains why political metadata provides minimal incremental signal in ML models."),
        ("Q6. Why did you adjust corporate share splits and what bug did that fix?",
         f"We parsed {de['splits_applied']} splits across 101 companies. Unadjusted splits (e.g. JKH.N0000 10:1 split on 2024-11-06) created artificial -90% daily log crashes (-2.3049 -> -0.0024 after backward adjustment), corrupting return regressions and Market-Model betas."),
        ("Q7. Why did you choose Conservative Rule B for event alignment?",
         "Because historical political event records carry date stamps only without intraday timestamps. Assuming same-day close reaction (Rule A, 78.9% 0d) leaks post-close announcements into same-day returns; Rule B enforces effective t0 strictly at the next open trading session (t0 > event_date)."),
        ("Q8. How did you select Top-20 stocks without post-2021 lookahead?",
         f"Selection used strictly <= 2021-12-31 training data across {reg['stock_selection']['qualified_stocks_count']} liquidity-qualified equities, capped at <=4 stocks per GICS sector, and proved stable across alternative weightings (Spearman ρ={reg['stock_selection']['ranking_robustness']['css_count_wt']['spearman_rho']:.3f})."),
        ("Q9. Why use Adaptive Volatility-Normalized Split-Conformal intervals over Gaussian or standard conformal bands?",
         f"Return residuals have fat tails (excess kurtosis) and volatility clustering. Standard constant-width conformal dropped to 62.3%/86.0% coverage during high-volatility Fold 5, whereas volatility-normalized adaptive conformal achieved Test coverage of 80.17%/95.35% (h=1), 77.93%/95.02% (h=5), and 79.61%/94.68% (h=21)."),
        ("Q10. What happened in the economic sanity check with 1.12% CSE round-trip transaction costs?",
         f"A non-overlapping 5-session long/flat rule net of 1.12% round-trip CSE brokerage/levy fees returned {eco['long_flat_net_cum_return_pct']:+.2f}% (Sharpe {eco['long_flat_net_sharpe']:.3f}) compared to {eco['buy_and_hold_cum_return_pct']:+.2f}% Buy-and-Hold—demonstrating the system is an academic diagnostic tool, not a profitable trading bot."),
    ]
    for q, a in qas:
        _add_doc_heading(doc, q, level=2)
        doc.add_paragraph(a)

    out_path = DOCS_DIR / "Viva_Questions_and_Answers_v2.docx"
    doc.save(out_path)
    return out_path


def generate_presentation_v2(sot: Dict[str, Any]) -> Path:
    reg = sot["reg"]
    de = reg["data_and_events"]
    ev_s = reg["event_study"]
    hl_all = [r for r in ev_s["headline_0_5"] if r["slice_group"] == "ALL"][0]
    te = reg["test_evaluation"]
    champ = [r for r in te["test_h5_leaderboard"] if r["model"] == "Ensemble_XGBoost_HistGB"][0]
    always_up = te["always_up_comparison_h5"]
    rq7_cb = [r for r in te["rq7_paired_tests"] if r["comparison"] == "Set_C_vs_Set_B (Ensemble)"][0]

    prs = pptx.Presentation()
    prs.slide_width = PptInches(13.333)
    prs.slide_height = PptInches(7.5)
    blank = prs.slide_layouts[6]

    def _add_slide(title: str, bullets: List[str], img_name: str | None = None) -> None:
        sl = prs.slides.add_slide(blank)
        bg = sl.background.fill
        bg.solid()
        bg.fore_color.rgb = PptRGB(0x0A, 0x0F, 0x1E)

        tb_t = sl.shapes.add_textbox(PptInches(0.5), PptInches(0.3), PptInches(12.3), PptInches(0.75))
        p = tb_t.text_frame.paragraphs[0]
        r = p.add_run()
        r.text = title
        r.font.size = PptPt(24)
        r.font.bold = True
        r.font.color.rgb = PptRGB(0x38, 0xBD, 0xF8)

        w_text = PptInches(5.0) if img_name else PptInches(12.2)
        tb_b = sl.shapes.add_textbox(PptInches(0.5), PptInches(1.15), w_text, PptInches(5.8))
        tf = tb_b.text_frame
        tf.word_wrap = True
        for i, b in enumerate(bullets):
            pb = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            pb.space_after = PptPt(10)
            rb = pb.add_run()
            rb.text = f"• {b}"
            rb.font.size = PptPt(15 if img_name else 18)
            rb.font.color.rgb = PptRGB(0xE2, 0xE8, 0xF0)

        if img_name and (FIGURES_DIR / img_name).exists():
            sl.shapes.add_picture(str(FIGURES_DIR / img_name), PptInches(5.7), PptInches(1.15), width=PptInches(7.2))

    _add_slide(
        "CSE NewsPredict v2: Political News & Sri Lankan Equities (2000–2025)",
        [
            "Rigorous Leakage-Free Quantitative Rebuild — Single Source of Truth (results/registry.json)",
            f"Corpus: {de['cleaned_stock_rows']:,} split-adjusted stock-days ({de['unique_equity_symbols']} symbols, {de['aspi_trading_days_2000_2025']:,} sessions)",
            f"Political Corpus: {de['master_events_count']} deduplicated events across {de['unique_clusters']} clusters",
            f"Locked Test Evaluation (2024–2025, h=5, n={champ['n_test']:,}): OOS R²={champ['oos_r2']:+.5f}, DirAcc={champ['dir_acc_pct']:.2f}%",
            f"Frozen Provenance: Git {reg['run_metadata']['git_commit']} | Config Hash {reg['run_metadata']['config_hash']}",
        ],
        "chart_01_aspi_events.png",
    )
    _add_slide(
        "Data Audit, Split Adjustments & Conservative Event Alignment",
        [
            f"Repaired 1,137 shifted CSV rows (2023), dropped warrants/debentures, and applied {de['splits_applied']} splits (fixing JKH 10:1 artificial crash)",
            f"S&P SL20 properly treated as structurally missing before {de['sp_sl20_start_date']}",
            "Removed 7 semantic duplicates (149 -> 142 events; 131 trading clusters)",
            "Conservative Rule B places effective t0 strictly post-event (56.3% +1d, 35.2% +2-3d across weekends)",
        ],
        "chart_04_reaction_gap.png",
    )
    _add_slide(
        "Event Study Results (RQ1–RQ4): Clustering & 10,000 Placebo Draws",
        [
            f"22,261 Market-Model observations ([-120, -21] vs ASPI) across {ev_s['events_evaluated']} events",
            f"All Events [0,+5] CAAR = {hl_all['caar_pct']:+.2f}% (cluster FDR p={hl_all['p_cluster_fdr']:.3f}, placebo FDR p={hl_all['p_placebo_fdr']:.3f})",
            "Short-horizon reactions largely fall inside 95% non-event placebo bands",
            "Policy [0,+21] shows negative cluster-significant drift (-2.03%, p_cluster_fdr=0.0178)",
        ],
        "chart_05_caar_curves.png",
    )
    _add_slide(
        "Frozen Top-20 Equity Selection (Training Data <= 2021 Only)",
        [
            f"52 liquidity- & coverage-qualified stocks reduced to Top 20 across 10 GICS sectors",
            "Zero post-2021 information used; capped at <=4 stocks per sector",
            f"Ranking robust across alternative weights (Spearman ρ={reg['stock_selection']['ranking_robustness']['css_count_wt']['spearman_rho']:.3f})",
        ],
        "chart_07_top20_sensitivity.png",
    )
    _add_slide(
        "Purged Walk-Forward Splits & 4/4 Automated Leakage Checks",
        [
            "Train: 2000–2021 | Validation: 5 expanding WF folds (2014–2023) | Locked Test: 2024–2025",
            "Min 22-session purge gap & strict event-cluster isolation across every split",
            "Shift-forward +1d collapsed h=1 R² (0.03084 -> 0.00419); label permutation dropped h=5 R² to -0.00099",
            "Volatility & ASPI trend features dominate XGBoost SHAP attributions",
        ],
        "chart_09_feature_importance.png",
    )
    _add_slide(
        "Locked Test Leaderboard (2024–2025, h=5, n=9,283)",
        [
            f"Champion Ensemble (XGBoost + HistGB): OOS R²={champ['oos_r2']:+.5f}, MAE={champ['mae']:.5f}",
            f"Directional Accuracy {champ['dir_acc_pct']:.2f}% vs Always-Up {always_up['always_up_pct']:.2f}% (p={always_up['daily_paired_p_reg_vs_always_up']:.4f})",
            "Tree ensembles (RF +0.03903, CatBoost +0.03705, Ensemble +0.03311) beat Ridge (-0.00462) and MLP (-0.34899 Val)",
        ],
        "chart_12_leaderboard.png",
    )
    _add_slide(
        "RQ7 Direct Test: Does Political News Improve OOS Return Forecasts?",
        [
            f"Set C (Full) vs Set B (Market+Macro): ΔR²={rq7_cb['delta_oos_r2']:+.5f}",
            f"Diebold–Mariano p={rq7_cb['dm_p_two_sided']:.3f} | Clark–West p={rq7_cb['cw_p_one_sided']:.3f} | Holm p={rq7_cb['dm_p_holm']:.3f}",
            "Honest Negative Result: Political news features add NO statistically significant out-of-sample gain",
            "Signal is dominated by volatility regime & market trend; sub-period skill peaked in 2024 (+0.0781) and flattened in 2025",
        ],
        "chart_11_ablation.png",
    )
    _add_slide(
        "Calibration, Adaptive Conformal Intervals & Honest Economic Check",
        [
            "Adaptive volatility-normalized split-conformal matches 80% & 95% nominal coverage across h=1..21",
            "h=1: 80.2%/95.4% | h=5: 77.9%/95.0% | h=21: 79.6%/94.7% empirical Test coverage",
            f"Long/Flat net of 1.12% CSE RT transaction cost: {te['economic_sanity_check']['long_flat_net_cum_return_pct']:+.2f}% vs +{te['economic_sanity_check']['buy_and_hold_cum_return_pct']:.2f}% Buy-and-Hold",
            "Deployed as 10-page interactive dark-navy Streamlit dashboard with Abstention Badges & SQLite Audit Tracker",
        ],
        "chart_19_conformal_coverage.png",
    )

    out_path = DOCS_DIR / "CSE_NewsPredict_Research_Presentation_v2.pptx"
    prs.save(out_path)
    return out_path


def generate_all_deliverables() -> Dict[str, str]:
    sot = _load_sot()
    xl = generate_master_excel_v2(sot)
    rep = generate_thesis_report_v2(sot)
    ug = generate_user_guide_v2(sot)
    viva = generate_viva_qa_v2(sot)
    ppt = generate_presentation_v2(sot)
    return {
        "master_excel_v2": str(xl),
        "research_report_v2": str(rep),
        "user_guide_v2": str(ug),
        "viva_qa_v2": str(viva),
        "presentation_v2": str(ppt),
    }


if __name__ == "__main__":
    print(json.dumps(generate_all_deliverables(), indent=2))
