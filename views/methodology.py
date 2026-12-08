"""Page 09 — Quantitative Research Methodology, RQ1–RQ9 Evidence & Feature Dictionary."""

import pandas as pd
import streamlit as st
from src.v2.config_loader import REPORTS_DIR
from src.v2.ui_helpers import load_registry, render_registry_chart


def render_methodology() -> None:
    reg = load_registry()
    de = reg["data_and_events"]
    ev_s = reg["event_study"]
    hl_all = [r for r in ev_s["headline_0_5"] if r["slice_group"] == "ALL"][0]
    te = reg["test_evaluation"]
    champ = [r for r in te["test_h5_leaderboard"] if r["model"] == "Ensemble_XGBoost_HistGB"][0]
    rq7_cb = [r for r in te["rq7_paired_tests"] if r["comparison"] == "Set_C_vs_Set_B (Ensemble)"][0]

    st.markdown("## Research Methodology, RQ1–RQ9 Answers & Leakage Safeguards")
    st.caption("Complete methodological reference backing CSE NewsPredict v2 for academic examination and viva voce defense.")

    with st.expander("Research Questions (RQ1–RQ9) & Honest Empirical Findings", expanded=True):
        st.markdown(
            f"""
- **RQ1 (Most Sensitive Stocks):** Ranked across 10 GICS sectors on training data (`2000–2021`, `52` liquidity-qualified equities -> `20` frozen). Top sensitivity: `SHL.N0000`, `AEL.N0000`, `TJL.N0000` (ranking stable across count-weighting, `Spearman ρ = 0.984`).
- **RQ2 (Government Policy Events):** `67` master policy events show insignificant short-term `[0,+5]` CAAR (`p_placebo_fdr = {hl_all['p_placebo_fdr']:.3f}` overall), with negative `[0,+21]` cluster drift (`-2.03%`, `p_cluster_fdr = 0.0178`).
- **RQ3 (Political Arrests):** `34` events exhibit insignificant abnormal drift across `[-1,+1]` through `[0,+21]` once clustered and placebo-tested.
- **RQ4 (Elections):** `41` elections across 4 types (`15` Parliamentary, `10` Presidential, `10` Provincial, `6` Local) remain mostly inside 95% placebo bands; Provincial elections carry larger `n` but weak impact.
- **RQ5 (Zero-Cost Sri Lankan NLP):** Word-boundary rules classifier achieves `87.3%` accuracy (`Weighted F1 = 0.900`) on `142` real historical event descriptions with `robots.txt` compliance.
- **RQ6 (Conditional Return Prediction):** Pre-registered `Ensemble_XGBoost_HistGB` achieves `OOS R² = {champ['oos_r2']:+.5f}` (`DirAcc = {champ['dir_acc_pct']:.2f}%` vs `Always-Up 50.44%`, `p = {te['always_up_comparison_h5']['daily_paired_p_reg_vs_always_up']:.4f}`) on frozen Test `2024–2025` (`n = {champ['n_test']:,}`).
- **RQ7 (Incremental Value of Political News — Direct Test):** **Negative / Null Result.** Adding Set C political features yields `ΔR² = {rq7_cb['delta_oos_r2']:+.5f}` vs Set B (`DM p = {rq7_cb['dm_p_two_sided']:.3f}`, `CW p = {rq7_cb['cw_p_one_sided']:.3f}`, `Holm p = {rq7_cb['dm_p_holm']:.3f}`).
- **RQ8 (Model Comparison):** Tree ensembles (`RandomForest +0.03903`, `CatBoost +0.03705`, `Ensemble +0.03311`, `XGBoost +0.03305`) decisively outperform linear (`Ridge -0.00462`), bounded deep learning (`MLP -0.34899` Val), and zero/drift baselines.
- **RQ9 (Uncertainty & Calibration Reliability):** Adaptive volatility-normalized split-conformal intervals achieve empirical Test coverage `80.17%/95.35%` (`h=1`), `77.93%/95.02%` (`h=5`), `79.61%/94.68%` (`h=21`) against 80%/95% targets.
            """
        )

    st.subheader("System Architecture & Leakage Controls")
    st.markdown(
        """
```mermaid
flowchart LR
    A[Raw CSE Archives 2000-2025] --> B[Split Adjustment & Integrity Check]
    C[149 Raw Events] --> D[Dedup 142 Events / 131 Clusters + Rule B t0]
    B & D --> E[Market Model Event Study -120..-21]
    E --> F[Frozen Top-20 Universe Train<=2021 Only]
    B & D & F --> G[Causal Pre-Market Panel 91,897 Rows / 73 Features]
    G --> H[5-Fold Expanding WF + 21d Purge/Embargo]
    H --> I[Frozen Ensemble + Isotonic + Adaptive Conformal]
    I --> J[Single Test Run 2024-2025 -> results/registry.json]
```
        """
    )

    st.subheader("Data Coverage & Missingness Audit (Chart 03)")
    render_registry_chart("chart_03_missing_heatmap", key_prefix="meth")

    st.subheader("Feature Dictionary (`reports/Feature_Dictionary_v2.xlsx`)")
    fd_path = REPORTS_DIR / "Feature_Dictionary_v2.xlsx"
    if fd_path.exists():
        st.dataframe(pd.read_excel(fd_path), use_container_width=True, hide_index=True)
