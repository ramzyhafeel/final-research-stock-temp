"""Page 03 — Frozen Top-20 Political-Sensitive CSE Stocks (Training Period Only)."""

import pandas as pd
import streamlit as st
from src.v2.ui_helpers import load_registry, load_selected_stocks_df, render_registry_chart


def render_top_stocks() -> None:
    reg = load_registry()
    ss = reg["stock_selection"]
    df_top = load_selected_stocks_df()

    st.markdown("## Top 20 Sensitive CSE Stocks (Frozen Pre-Test Universe)")
    st.caption(
        f"Selected strictly on Training data (2000–2021) from `{ss['qualified_stocks_count']}` liquidity- and coverage-qualified CSE equities "
        f"using equal-weighted standardized absolute abnormal returns (|SCAR|), and frozen before validation and testing."
    )

    k1, k2, k3, k4 = st.columns(4)
    rob = ss["ranking_robustness"]
    k1.metric("Qualified CSE Universe", f"{ss['qualified_stocks_count']} stocks", "Min 15 events & liquidity pass")
    k2.metric("Frozen Top-20 Sectors", f"{len(ss['top20_sectors'])} GICS Sectors", "Zero sector > 4 stocks")
    k3.metric("Rank Stability (Count-Wt)", f"ρ = {rob['css_count_wt']['spearman_rho']:.3f}", "Spearman vs Equal-Wt")
    k4.metric("Rank Stability (Policy / Elec)", f"ρ = {rob['css_policy_heavy']['spearman_rho']:.3f} / {rob['css_election_heavy']['spearman_rho']:.3f}", "Sensitivity audit passed")

    render_registry_chart("chart_07_top20_sensitivity", key_prefix="top20")

    st.markdown("---")
    st.subheader("Frozen Top-20 Equity Specifications & Test Skill")
    per_stk = {r["stock_symbol"]: r for r in reg["test_evaluation"]["per_stock_h5"]}
    rows_disp = []
    for _, r in df_top.iterrows():
        sym = r["stock_symbol"]
        te_r = per_stk.get(sym, {})
        rows_disp.append({
            "Rank": int(r["rank"]),
            "Symbol": sym,
            "Company": r["company_name"],
            "Sector": r["sector"],
            "CSS (Equal Wt)": round(float(r["css_equal"]), 3),
            "Policy |SCAR|": round(float(r["policy_sensitivity"]), 3),
            "Arrest |SCAR|": round(float(r["arrest_sensitivity"]), 3),
            "Election |SCAR|": round(float(r["election_sensitivity"]), 3),
            "Train Events": int(r["train_events_total"]),
            "Test OOS R² (h=5)": te_r.get("oos_r2"),
            "Test DirAcc (%)": te_r.get("dir_acc_pct"),
        })
    st.dataframe(pd.DataFrame(rows_disp), use_container_width=True, hide_index=True)

    st.subheader("Jump to Stock Analysis")
    sel_sym = st.selectbox("Select Stock to Inspect Historical Price & Event CARs:", df_top["stock_symbol"].tolist())
    if st.button(f"Open Historical Analysis for {sel_sym}", type="primary"):
        st.session_state["selected_stock_for_analysis"] = sel_sym
        st.session_state["nav_page"] = "stock_analysis"
        st.rerun()
