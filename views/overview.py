"""Page 01 — Overview Dashboard (Driven Strictly by results/registry.json)."""

import streamlit as st
from src.database import get_articles
from src.v2.ui_helpers import (
    load_registry,
    load_trading_calendar_df,
    render_academic_disclaimer_banner,
    render_registry_chart,
)


def render_overview() -> None:
    reg = load_registry()
    de = reg["data_and_events"]
    ev_s = reg["event_study"]
    hl_all = [r for r in ev_s["headline_0_5"] if r["slice_group"] == "ALL"][0]
    te = reg["test_evaluation"]
    champ = [r for r in te["test_h5_leaderboard"] if r["model"] == "Ensemble_XGBoost_HistGB"][0]
    always_up = te["always_up_comparison_h5"]
    rq7_cb = [r for r in te["rq7_paired_tests"] if r["comparison"] == "Set_C_vs_Set_B (Ensemble)"][0]

    df_cal = load_trading_calendar_df().sort_values("date")
    latest_aspi = float(df_cal["aspi"].iloc[-1])
    latest_date = str(df_cal["date_str"].iloc[-1])

    st.markdown("## CSE NewsPredict v2 — Executive Research Overview")
    render_academic_disclaimer_banner()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("CSE Sessions (2000–2025)", f"{de['aspi_trading_days_2000_2025']:,}", f"Latest ASPI {latest_aspi:,.1f} ({latest_date})")
    c2.metric("Master Political Events", f"{de['master_events_count']}", f"{de['unique_clusters']} clusters ({de['exact_duplicates_dropped']} dups removed)")
    c3.metric("Champion Test OOS R² (h=5)", f"{champ['oos_r2']:+.5f}", f"DirAcc {champ['dir_acc_pct']:.2f}% vs Always-Up {always_up['always_up_pct']:.2f}%")
    c4.metric("RQ7 Political Lift (Set C vs B)", f"{rq7_cb['delta_oos_r2']:+.5f}", f"DM p={rq7_cb['dm_p_two_sided']:.3f} (Not Significant)")

    with st.container(border=True):
        st.markdown(
            f"**Headline Honest Finding:** Across `{de['cleaned_stock_rows']:,}` split-adjusted equity rows (`{de['unique_equity_symbols']}` CSE symbols) "
            f"and `{ev_s['usable_stock_event_obs']:,}` market-model event-study observations, political events induce **statistically insignificant short-term CAAR** "
            f"once clustered and placebo-tested (`[0,+5] CAAR = {hl_all['caar_pct']:+.2f}%`, `p_placebo_fdr = {hl_all['p_placebo_fdr']:.3f}`). "
            f"On the frozen `2024–2025` Test set (`n = {champ['n_test']:,}` at `h=5`), the Ensemble XGBoost + HistGB model beats the expanding mean (`OOS R² = {champ['oos_r2']:+.5f}`) "
            f"and Always-Up baseline (`p = {always_up['daily_paired_p_reg_vs_always_up']:.4f}`), driven primarily by market volatility and ASPI momentum; adding political news features yields an insignificant incremental lift (`DM p = {rq7_cb['dm_p_two_sided']:.3f}`)."
        )

    tab1, tab2, tab3 = st.tabs(["ASPI & Election Windows", "20d Volatility & Events", "Test Model Leaderboard"])
    with tab1:
        render_registry_chart("chart_01_aspi_events", key_prefix="ov")
    with tab2:
        render_registry_chart("chart_02_aspi_volatility", key_prefix="ov")
    with tab3:
        render_registry_chart("chart_12_leaderboard", key_prefix="ov")

    st.markdown("---")
    st.subheader("Latest Collected Sri Lankan News")
    articles = get_articles(category="ALL", limit=4)
    if not articles:
        st.info("No articles cached yet. Open Page 02 (Live News) to fetch Sri Lankan RSS feeds.")
    else:
        cols = st.columns(2)
        for idx, art in enumerate(articles):
            cat = art.get("event_category", "OTHER")
            badge_col = "#F97316" if cat == "GOVERNMENT_POLICY" else ("#EF4444" if cat == "POLITICAL_ARREST" else ("#3B82F6" if cat == "ELECTION" else "#94A3B8"))
            with cols[idx % 2]:
                with st.container(border=True):
                    st.markdown(f"<span style='color:{badge_col};font-weight:700;'>[{cat}]</span> <b>{art['title']}</b>", unsafe_allow_html=True)
                    st.caption(f"{art['source_name']} | {art.get('published_at', '')}")
                    if st.button("Predict Impact", key=f"ov_pred_{art['article_id']}"):
                        st.session_state["selected_article_for_pred"] = art
                        st.session_state["nav_page"] = "news_prediction"
                        st.rerun()
