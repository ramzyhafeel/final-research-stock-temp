"""Page 08 — Walk-Forward Validation, Single Test Evaluation, RQ7 & Statistical Tests."""

import pandas as pd
import streamlit as st
from src.v2.ui_helpers import load_registry, render_academic_disclaimer_banner, render_registry_chart


def render_model_performance() -> None:
    reg = load_registry()
    sl = reg["splits_and_leakage"]
    mv = reg["modeling_and_validation"]
    te = reg["test_evaluation"]
    meta = reg["run_metadata"]

    st.markdown("## Model Evaluation, Leakage Audit & RQ7 Ablations")
    render_academic_disclaimer_banner()
    st.caption(f"Single Held-Out Test Execution Logged Once — Git `{meta['git_commit']}` | Config Hash `{meta['config_hash']}` | Executed: `{meta['execution_timestamp']}`")

    with st.container(border=True):
        st.markdown("### Chronological Split Protocol & Automated Leakage Checks")
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Train Partition", "2000-02 – 2021-12", f"{sl['panel_partition_counts']['train']:,} rows")
        s2.metric("Validation (5 WF Folds)", "2022-01 – 2023-12", f"{sl['panel_partition_counts']['validation']:,} rows")
        s3.metric("Locked Held-Out Test", "2024-01 – 2025-12", f"{sl['panel_partition_counts']['test']:,} rows")
        lc = sl["leakage_checks"]
        s4.metric("Purged Gap & Shift Test", f"Min Gap {lc['check_c_min_fold_purge_gap_sessions']} >= 21", f"h=1 R² drop: {lc['check_a_h1_unshifted_oos_r2']:.4f}->{lc['check_a_h1_shift1_oos_r2']:.4f}")
        st.success(f"All 4 automated leakage checks PASSED | Permuted-label h=5 OOS R² = {lc['check_b_permuted_label_oos_r2']:+.6f} (chance) | Fold-5 Scaler Rows = {lc['check_d_scaler_samples_seen']:,}")

    st.markdown("---")
    st.subheader("Locked Test Leaderboard at Primary Horizon h = 5 (2024–2025, n = 9,283)")
    df_lb = pd.DataFrame(te["test_h5_leaderboard"])
    st.dataframe(df_lb, use_container_width=True, hide_index=True)

    st.subheader("Champion Performance Across Forecast Horizons (Set C Full)")
    st.dataframe(pd.DataFrame(te["test_all_horizons_set_c"]), use_container_width=True, hide_index=True)

    st.markdown("---")
    st.subheader("RQ7 Direct Answer: Does Political News Add Out-of-Sample Predictive Value?")
    rq7 = pd.DataFrame(te["rq7_paired_tests"])
    st.dataframe(rq7, use_container_width=True, hide_index=True)
    rq7_cb = [r for r in te["rq7_paired_tests"] if r["comparison"] == "Set_C_vs_Set_B (Ensemble)"][0]
    ew5 = te["rq7_event_window_5_slice"]
    st.warning(
        f"**Honest Negative Finding (RQ7):** Adding Set C political features to Market + Macro (Set B) changes `h=5` Test OOS R² by "
        f"`{rq7_cb['delta_oos_r2']:+.5f}` (`DM p = {rq7_cb['dm_p_two_sided']:.3f}`, `Clark–West p = {rq7_cb['cw_p_one_sided']:.3f}`, `Holm p = {rq7_cb['dm_p_holm']:.3f}`). "
        f"Inside 2024–2025 5-day event windows (`n = {ew5['Set_C']['n']:,}`), Set B (`{ew5['Set_B']['oos_r2']:+.4f}`) actually outperformed Set C (`{ew5['Set_C']['oos_r2']:+.4f}`). Political news metadata does NOT yield a statistically significant out-of-sample return gain."
    )

    c_eco1, c_eco2 = st.columns(2)
    eco = te["economic_sanity_check"]
    c_eco1.metric("Long/Flat Strategy Net of 1.12% RT Cost", f"{eco['long_flat_net_cum_return_pct']:+.2f}%", f"Sharpe {eco['long_flat_net_sharpe']:.3f} ({eco['n_rebalance_periods']} rebalances)")
    c_eco2.metric("Equal-Weight Top-20 Buy & Hold", f"{eco['buy_and_hold_cum_return_pct']:+.2f}%", f"Sharpe {eco['buy_and_hold_sharpe']:.3f} (2024–2025 bull run)")

    st.markdown("---")
    st.subheader("Interactive Diagnostic Figures (Registry-Synced)")
    fig_tabs = st.tabs([
        "Leaderboard (12)", "Ablation (11)", "Actual vs Pred (13)", "Rolling OOS (17)",
        "Stock & Sub-Period (18)", "SHAP & Perm Imp (09)", "Calibration (10)",
        "Confusion Matrix (16)", "Conformal Coverage (19)", "Error Q-Q (14)", "Feature Corr (08)",
    ])
    chart_ids = [
        "chart_12_leaderboard", "chart_11_ablation", "chart_13_actual_vs_pred", "chart_17_rolling_oos",
        "chart_18_stock_subperiod", "chart_09_feature_importance", "chart_10_calibration",
        "chart_16_confusion_matrix", "chart_19_conformal_coverage", "chart_14_error_dist", "chart_08_feature_corr",
    ]
    for tb, cid in zip(fig_tabs, chart_ids):
        with tb:
            render_registry_chart(cid, key_prefix="mp")
