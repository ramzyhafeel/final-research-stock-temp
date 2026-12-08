"""Page 05 — News-Driven Stock Prediction Engine (Live / Historical Replay / Hypothetical Modes)."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.database import get_articles
from src.news.news_classifier import classify_news_text
from src.v2.config_loader import DATA_V2_DIR
from src.v2.prediction_engine import PredictionEngineV2
from src.v2.ui_helpers import (
    THEME_COLORS,
    load_master_events_df,
    load_selected_stocks_df,
    render_academic_disclaimer_banner,
    render_registry_chart,
)


@st.cache_resource(show_spinner="Loading frozen Champion Ensemble (XGBoost + HistGB + Isotonic + Conformal)...")
def _get_engine() -> PredictionEngineV2:
    return PredictionEngineV2()


@st.cache_data(show_spinner=False)
def _load_trailing_prices(symbol: str, origin_date: str, n_days: int = 35) -> pd.DataFrame:
    df = pd.read_parquet(DATA_V2_DIR / "cleaned_stock_data.parquet", columns=["stock_symbol", "date", "adj_close"])
    sub = df[df["stock_symbol"] == symbol].copy()
    sub["date_str"] = pd.to_datetime(sub["date"]).dt.strftime("%Y-%m-%d")
    sub = sub[sub["date_str"] <= origin_date].sort_values("date").tail(n_days)
    return sub


def render_news_prediction() -> None:
    st.markdown("## News-Driven Multi-Horizon Stock Prediction")
    render_academic_disclaimer_banner()

    engine = _get_engine()
    top_stocks = load_selected_stocks_df()["stock_symbol"].tolist()
    df_ev = load_master_events_df().sort_values("event_date", ascending=False)

    mode_choice = st.radio(
        "Forecasting Mode",
        [
            "MODE A: Live News Forecast",
            "MODE B: Historical Event Replay (2000–2025)",
            "MODE C: Hypothetical Event Simulation",
        ],
        horizontal=True,
    )

    c_stk, c_save = st.columns([2, 1])
    stock_symbol = c_stk.selectbox("Target Frozen Equity (Top-20 Universe)", top_stocks, index=top_stocks.index("COMB.N0000") if "COMB.N0000" in top_stocks else 0)
    log_enabled = c_save.checkbox("Log forecast to Prediction Tracker (SQLite)", value=False)

    sel_event_id = None
    headline = ""
    category = "GOVERNMENT_POLICY"
    stage = "None"
    election_type = "None"
    article_id = None

    if mode_choice.startswith("MODE A"):
        articles = get_articles(category="ALL", limit=60)
        if not articles:
            st.warning("No cached Sri Lankan news articles found. Fetch real feeds in Page 02 (Live News) first.")
            return
        passed = st.session_state.get("selected_article_for_pred")
        titles = [f"[{a.get('event_category', 'OTHER')}] {a['title']}" for a in articles]
        def_i = 0
        if passed:
            for i, a in enumerate(articles):
                if a.get("article_id") == passed.get("article_id") or a.get("title") == passed.get("title"):
                    def_i = i
                    break
        pick = st.selectbox("Select Real Collected Sri Lankan Article", titles, index=def_i)
        art = articles[titles.index(pick)]
        article_id = art.get("article_id")
        headline = art["title"]
        category = art.get("event_category", "OTHER")
        st.caption(f"Source: {art['source_name']} | Published: {art.get('published_at', '')} | Classified Category: **{category}**")

    elif mode_choice.startswith("MODE B"):
        ev_labels = [f"{r['event_id']} | {str(r['event_date'])[:10]} | {r['event_category']} | {r['event_title']}" for _, r in df_ev.iterrows()]
        # Default to Sept 2024 Presidential Election (held-out Test)
        def_ev = 0
        for i, lbl in enumerate(ev_labels):
            if lbl.startswith("EL-2024-0043"):
                def_ev = i
                break
        pick_ev = st.selectbox("Select Verified Master Event (strict causal origin t0 - 1)", ev_labels, index=def_ev)
        sel_event_id = pick_ev.split(" | ")[0]
        ev_row = df_ev[df_ev["event_id"] == sel_event_id].iloc[0]
        headline = str(ev_row["event_title"])
        category = str(ev_row["event_category"])
        stage = str(ev_row.get("event_stage", "None"))
        st.caption(f"Raw Date: {str(ev_row['event_date'])[:10]} -> Effective t0: {str(ev_row['t0_date'])[:10]} (Rule B gap: {int(ev_row['reaction_gap_days'])}d) | Source: {ev_row.get('source_1_name', '')}")

    else:
        st.warning("HYPOTHETICAL SCENARIO SIMULATION — Synthetic event flags applied over latest real stock state. Never confuse hypothetical tests with empirical evidence.")
        hc1, hc2, hc3 = st.columns([3, 1, 1])
        headline = hc1.text_input("Hypothetical Headline", value="Central Bank cuts benchmark policy rate by 50 bps amid stable inflation")
        category = hc2.selectbox("Category", ["GOVERNMENT_POLICY", "POLITICAL_ARREST", "ELECTION"])
        stage = hc3.selectbox("Stage (if Election)", ["None", "Announcement_Dissolution", "Polling_Result", "Crisis_Ruling", "Postponement"])
        if category == "ELECTION":
            election_type = st.selectbox("Election Type", ["Presidential", "Parliamentary", "Provincial", "Local"])
        cls_cat, cls_sub, cls_conf = classify_news_text(headline, "")
        st.caption(f"Rules-Based Text Classifier Check -> Category: `{cls_cat}` ({cls_sub}), Score: `{cls_conf:.2f}`")

    if st.button("Generate Multi-Horizon Forecast (h = 1, 5, 21)", type="primary"):
        if mode_choice.startswith("MODE B") and sel_event_id:
            res = engine.predict_historical_replay(sel_event_id, stock_symbol, horizons=(1, 5, 21), log_to_tracker=log_enabled)
        elif mode_choice.startswith("MODE A"):
            res = engine.predict_live_or_hypothetical(
                stock_symbol=stock_symbol, category=category, headline=headline, mode="LIVE",
                article_id=article_id, horizons=(1, 5, 21), log_to_tracker=log_enabled,
            )
        else:
            res = engine.predict_live_or_hypothetical(
                stock_symbol=stock_symbol, category=category, headline=headline, mode="HYPOTHETICAL",
                stage=stage, election_type=election_type, horizons=(1, 5, 21), log_to_tracker=log_enabled,
            )
        st.session_state["last_v2_pred_result"] = res

    res = st.session_state.get("last_v2_pred_result")
    if not res:
        st.info("Select parameters above and click **Generate Multi-Horizon Forecast**.")
        return

    st.markdown("---")
    b_col1, b_col2 = st.columns([2, 1])
    b_col1.markdown(f"### Forecast Output: `{res['stock_symbol']}` | Mode: `{res['mode']}`")
    b_col1.caption(f"Origin Close Date: `{res['origin_date']}` | Baseline Split-Adj Close: `LKR {res['baseline_close']:,.2f}` | Freshness: `{res['data_freshness']}`")
    b_col2.metric("Reliability Badge", res["reliability_badge"])

    if res["abstained"]:
        st.error(f"**ABSTENTION / CAUTION TRIGGERED:** {res['abstain_reason']}. Numerical model outputs are shown below for research transparency only; do not rely on this forecast operationally.")

    # Multi-horizon discrete KPI cards
    st.subheader("Discrete Horizon Forecasts (h = 1, 5, 21 Sessions)")
    cols = st.columns(3)
    for col, fc in zip(cols, res["forecasts"]):
        with col:
            with st.container(border=True):
                st.markdown(f"#### h = {fc['horizon']} Sessions")
                st.metric("Predicted Log Return", f"{fc['predicted_pct_ret']:+.3f}%", f"Est. Price: LKR {fc['predicted_price']:,.2f}")
                st.write(f"**Calibrated P(UP):** `{fc['prob_up_calibrated']*100:.1f}%` -> `{fc['predicted_direction']}`")
                st.write(f"**80% Conformal Band:** `[{fc['ci80_ret_lo']:+.2f}%, {fc['ci80_ret_hi']:+.2f}%]` (LKR {fc['ci80_price_lo']:,.2f}–{fc['ci80_price_hi']:,.2f})")
                st.write(f"**95% Conformal Band:** `[{fc['ci95_ret_lo']:+.2f}%, {fc['ci95_ret_hi']:+.2f}%]` (LKR {fc['ci95_price_lo']:,.2f}–{fc['ci95_price_hi']:,.2f})")
                st.caption(f"Frozen Test Empirical Coverage: 80%->{fc['conformal_emp80_test_pct']:.1f}%, 95%->{fc['conformal_emp95_test_pct']:.1f}%")
                if "actual_pct_ret" in fc:
                    hit_str = "CORRECT" if fc["direction_correct"] else "MISSED"
                    in95 = "Inside 95% CI" if fc["inside_95"] else "Outside 95% CI"
                    st.success(f"**Realized Outcome:** `{fc['actual_pct_ret']:+.3f}%` (LKR {fc['actual_price']:,.2f}) | Dir: {hit_str} | {in95}")

    # Trajectory Chart: SOLID historical line + SEPARATE discrete forecast markers (no fake interpolated daily lines!)
    hist_trail = _load_trailing_prices(res["stock_symbol"], res["origin_date"], n_days=35)
    fig_traj = go.Figure()
    if not hist_trail.empty:
        fig_traj.add_trace(
            go.Scatter(
                x=list(range(-len(hist_trail) + 1, 1)),
                y=hist_trail["adj_close"],
                mode="lines",
                name="Historical Split-Adj Close (Solid)",
                line=dict(color=THEME_COLORS["accent"], width=2.2),
            )
        )
    hs = [fc["horizon"] for fc in res["forecasts"]]
    px_preds = [fc["predicted_price"] for fc in res["forecasts"]]
    err95_hi = [fc["ci95_price_hi"] - fc["predicted_price"] for fc in res["forecasts"]]
    err95_lo = [fc["predicted_price"] - fc["ci95_price_lo"] for fc in res["forecasts"]]
    fig_traj.add_trace(
        go.Scatter(
            x=hs,
            y=px_preds,
            mode="markers",
            name="Point Forecasts (h=1, 5, 21) ± 95% Adaptive Conformal",
            marker=dict(color=THEME_COLORS["up"], size=11, symbol="diamond", line=dict(color="#FFFFFF", width=1)),
            error_y=dict(type="data", symmetric=False, array=err95_hi, arrayminus=err95_lo, color="#94A3B8", thickness=1.8, width=6),
        )
    )
    act_hs = [fc["horizon"] for fc in res["forecasts"] if "actual_price" in fc]
    act_px = [fc["actual_price"] for fc in res["forecasts"] if "actual_price" in fc]
    if act_hs:
        fig_traj.add_trace(
            go.Scatter(
                x=act_hs,
                y=act_px,
                mode="markers",
                name="Realized Outcome (Held-Out Replay)",
                marker=dict(color="#FACC15", size=11, symbol="star"),
            )
        )
    fig_traj.add_vline(x=0, line_dash="dash", line_color="#64748B", annotation_text="Origin (t=0)")
    fig_traj.update_layout(
        template="plotly_dark", paper_bgcolor=THEME_COLORS["bg"], plot_bgcolor=THEME_COLORS["card"],
        title="Historical Price Line & Discrete Horizon Forecast Markers (No Interpolated Paths)",
        xaxis_title="Trading Sessions Relative to Forecast Origin", yaxis_title="Price (LKR, Split-Adjusted)",
        height=440, legend=dict(orientation="h", y=1.08),
    )
    st.plotly_chart(fig_traj, use_container_width=True)

    # Local SHAP Explanation + Non-Causal Caveat + Analogous Events
    c_shap, c_sim = st.columns(2)
    with c_shap:
        st.subheader("Local SHAP Feature Attribution (h=5 XGBoost)")
        sh = res["shap"]
        df_sh = pd.DataFrame(sh["top_drivers"]).iloc[::-1]
        fig_sh = go.Figure(
            go.Bar(
                x=df_sh["shap_pct"],
                y=df_sh["feature"],
                orientation="h",
                marker_color=[THEME_COLORS["up"] if v >= 0 else THEME_COLORS["down"] for v in df_sh["shap_pct"]],
                text=[f"{v:+.3f}%" for v in df_sh["shap_pct"]],
                textposition="outside",
            )
        )
        fig_sh.update_layout(template="plotly_dark", paper_bgcolor=THEME_COLORS["bg"], plot_bgcolor=THEME_COLORS["card"], height=360, xaxis_title="SHAP Contribution (% Log Return)")
        st.plotly_chart(fig_sh, use_container_width=True)
        st.info(sh["non_causal_caveat"])

    with c_sim:
        st.subheader(f"Analogous Historical Events for {res['stock_symbol']}")
        if res["similar_events"]:
            st.dataframe(pd.DataFrame(res["similar_events"]), use_container_width=True, hide_index=True)
        else:
            st.info("No matching historical events for this stock/category.")

    with st.expander("Aggregate Held-Out Event Path Coverage Chart (Chart 15)", expanded=False):
        render_registry_chart("chart_15_event_paths", key_prefix="np")
