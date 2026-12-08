"""Page 10 — Single-Source-of-Truth Research Artifacts & Downloads."""

from pathlib import Path
import streamlit as st
from src.v2.config_loader import FIGURES_DIR, MODELS_V2_DIR, REPORTS_DIR, RESULTS_DIR, WORKSPACE_DIR

EXPORTS_DIR = WORKSPACE_DIR / "data" / "exports"


def _dl_card(col, title: str, desc: str, path: Path, mime: str, key: str) -> None:
    with col:
        with st.container(border=True):
            st.markdown(f"#### {title}")
            st.write(desc)
            if path.exists():
                st.download_button(
                    f"Download {path.name}",
                    data=path.read_bytes(),
                    file_name=path.name,
                    mime=mime,
                    key=key,
                    use_container_width=True,
                )
            else:
                st.info(f"Pending build: `{path.name}`")


def render_downloads() -> None:
    st.markdown("## Research Artifacts & Single-Source-of-Truth Downloads")
    st.caption("All registry files, cleaned Excel workbooks, Optuna logs, charts, and thesis documents.")

    DOCS_DIR = WORKSPACE_DIR / "docs"
    XLSX_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    PPTX_MIME = "application/vnd.openxmlformats-officedocument.presentationml.presentation"

    st.subheader("1. Single-Source-of-Truth Registry & Provenance")
    r1, r2, r3 = st.columns(3)
    _dl_card(r1, "Results Registry (JSON)", "Canonical metrics, splits, event study, and test numbers.", RESULTS_DIR / "registry.json", "application/json", "dl_reg_json")
    _dl_card(r2, "Results Registry (Parquet)", "Flattened tabular registry for automated checks.", RESULTS_DIR / "registry.parquet", "application/octet-stream", "dl_reg_pq")
    _dl_card(r3, "Model Card & Test Lock", "Frozen champion architecture, limits, and abstention rules.", MODELS_V2_DIR / "MODEL_CARD.md", "text/markdown", "dl_mc")

    st.subheader("2. Quantitative Datasets & Workbooks")
    d1, d2, d3 = st.columns(3)
    _dl_card(d1, "Master Research Dataset v2 (Excel)", "Multi-sheet Excel export synced with v2 registry.", EXPORTS_DIR / "CSE_Political_News_Master_Dataset_v2.xlsx", XLSX_MIME, "dl_master_xl")
    _dl_card(d2, "Event Study Results v2", "Market-Model, BMP, Corrado, Placebo, and BH-FDR tests.", REPORTS_DIR / "Event_Study_Results_v2.xlsx", XLSX_MIME, "dl_es_xl")
    _dl_card(d3, "Master Political Events CSV", "142 deduplicated events with Rule B & Rule A t0.", REPORTS_DIR / "v2_master_events.csv", "text/csv", "dl_ev_csv")

    d4, d5, d6 = st.columns(3)
    _dl_card(d4, "All Stock Rankings v2", "52 qualified equities + frozen Top-20 robustness checks.", REPORTS_DIR / "All_Stock_Rankings_v2.xlsx", XLSX_MIME, "dl_rk_xl")
    _dl_card(d5, "Feature Dictionary v2", "73 causal features with source, lag & leakage review.", REPORTS_DIR / "Feature_Dictionary_v2.xlsx", XLSX_MIME, "dl_fd_xl")
    _dl_card(d6, "Optuna Validation Trials CSV", "Full logged validation hyperparameter search history.", REPORTS_DIR / "v2_optuna_trials.csv", "text/csv", "dl_opt_csv")

    st.subheader("3. Academic Thesis, User Guide, Viva Q&A & Presentation")
    a1, a2, a3, a4 = st.columns(4)
    _dl_card(a1, "Research Report v2 (DOCX)", "Complete quantitative thesis report from registry numbers.", DOCS_DIR / "Final_Research_Report_v2.docx", DOCX_MIME, "dl_rep_docx")
    _dl_card(a2, "System User Guide v2 (DOCX)", "Operational guide for web dashboard & live RSS pipeline.", DOCS_DIR / "User_Guide_v2.docx", DOCX_MIME, "dl_ug_docx")
    _dl_card(a3, "Viva Q&A Defense v2 (DOCX)", "Methodological & leakage defense Q&A bank.", DOCS_DIR / "Viva_Questions_and_Answers_v2.docx", DOCX_MIME, "dl_viva_docx")
    _dl_card(a4, "Research Presentation (PPTX)", "Executive slide deck synced with registry numbers.", DOCS_DIR / "CSE_NewsPredict_Research_Presentation_v2.pptx", PPTX_MIME, "dl_pptx")

    st.subheader("4. 20 Publication Charts Catalog & Exports")
    cat_p = FIGURES_DIR / "charts_catalog.json"
    if cat_p.exists():
        st.download_button("Download Charts Catalog Metadata (JSON)", data=cat_p.read_bytes(), file_name="charts_catalog.json", mime="application/json", key="dl_cat_json")
