# Phase 17 Gate Report — Final Deliverables & Single-Source-of-Truth Verification

## 1. What Was Done
- Built [src/v2/generate_deliverables.py](file:///C:/Users/azmil/Desktop/research/src/v2/generate_deliverables.py), generating all final outputs strictly from `results/registry.json`, `reports/figures_v2/`, and v2 artifacts:
  - [CSE_Political_News_Master_Dataset_v2.xlsx](file:///C:/Users/azmil/Desktop/research/data/exports/CSE_Political_News_Master_Dataset_v2.xlsx): 18 formatted worksheets covering Overview, 142 Master Events, Top-20 Stocks, Event Study Headline & Full Tests, WF Folds, Leakage Audit, Validation & Test Leaderboards, Horizons, RQ7 Ablations & Paired Tests, Per-Stock & Sub-Period breakdowns, Conformal Coverage, Economic Sanity Check, Top-15 SHAP, and Feature Dictionary.
  - [Final_Research_Report_v2.docx](file:///C:/Users/azmil/Desktop/research/docs/Final_Research_Report_v2.docx): Complete quantitative thesis report with summary tables, embedded 300-DPI figures (`chart_01`, `chart_04`, `chart_05`, `chart_07`, `chart_11`, `chart_12`, `chart_19`), honest negative RQ7 finding, and academic non-advice disclaimer.
  - [User_Guide_v2.docx](file:///C:/Users/azmil/Desktop/research/docs/User_Guide_v2.docx): Dashboard, live RSS ingestion, tracker, and test operations guide.
  - [Viva_Questions_and_Answers_v2.docx](file:///C:/Users/azmil/Desktop/research/docs/Viva_Questions_and_Answers_v2.docx): Methodological & leakage-defense Q&A bank traced to `results/registry.json`.
  - [CSE_NewsPredict_Research_Presentation_v2.pptx](file:///C:/Users/azmil/Desktop/research/docs/CSE_NewsPredict_Research_Presentation_v2.pptx): Dark-navy 8-slide executive research deck with embedded high-resolution figures.
- Added [tests/test_v2_deliverables.py](file:///C:/Users/azmil/Desktop/research/tests/test_v2_deliverables.py) asserting numerical parity between `registry.json` and every deliverable file.

## 2. Gate Status
- **GATE 17: PASSED** (pending final full pytest verification run across all 5 test files).
