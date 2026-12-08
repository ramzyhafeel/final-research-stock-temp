"""Page 04 — Stock Analysis & Split-Adjusted Historical Event Overlay."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.v2.config_loader import DATA_V2_DIR
from src.v2.ui_helpers import (
    THEME_COLORS,
    load_master_events_df,
    load_selected_stocks_df,
    load_trading_calendar_df,
    render_registry_chart,
)


@st.cache_data(show_spinner=False)
def _load_stock_history_v2(symbol: str) -> pd.DataFrame:
    df = pd.read_parquet(DATA_V2_DIR / "cleaned_stock_data.parquet")
    sub = df[df["stock_symbol"] == symbol].copy()
    sub["date"] = pd.to_datetime(sub["date"])
    return sub.sort_values("date")


@st.cache_data(show_spinner=False)
def _load_stock_impacts_v2(symbol: str) -> pd.DataFrame:
    df = pd.read_parquet(DATA_V2_DIR / "event_study_stock_impacts.parquet")
    return df[df["stock_symbol"] == symbol].sort_values("event_date", ascending=False)


def render_stock_analysis() -> None:
    st.markdown("## Stock Market Analysis & Split-Adjusted Event Overlay")
    st.caption("Strictly split-adjusted closes (`adj_close`), normalized trading turnover, ASPI comparison, and Market-Model event CARs.")

    df_top = load_selected_stocks_df()
    symbols = df_top["stock_symbol"].tolist()
    default_sym = st.session_state.get("selected_stock_for_analysis", symbols[0])
    idx = symbols.index(default_sym) if default_sym in symbols else 0

    c1, c2, c3 = st.columns([2, 2, 1])
    symbol = c1.selectbox("Listed Equity (Top-20 Universe)", symbols, index=idx)
    t_range = c2.radio("Lookback Window", ["3M", "1Y", "3Y", "5Y", "FULL"], horizontal=True, index=2)
    show_aspi = c3.checkbox("Overlay ASPI (Rebased)", value=True)

    df_h = _load_stock_history_v2(symbol)
    df_ev = load_master_events_df()
    df_cal = load_trading_calendar_df()

    if df_h.empty:
        st.warning(f"No rows found for {symbol}.")
        return

    latest = df_h.iloc[-1]
    prev = df_h.iloc[-2] if len(df_h) > 1 else latest
    chg = (float(latest["adj_close"]) / float(prev["adj_close"]) - 1.0) * 100.0 if float(prev["adj_close"]) > 0 else 0.0

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Latest Split-Adj Close", f"LKR {float(latest['adj_close']):,.2f}", f"{chg:+.2f}%")
    m2.metric("Unadjusted Raw Close", f"LKR {float(latest['close_price']):,.2f}", f"Split factor: {float(latest.get('cum_split_factor', 1.0)):.2f}")
    m3.metric("Trading Volume", f"{float(latest.get('trading_volume', 0) or 0):,.0f}", f"Turnover LKR {float(latest.get('turnover', 0) or 0):,.0f}")
    m4.metric("Data Freshness", "HISTORICAL EOD", str(latest["date"])[:10])

    max_d = df_h["date"].max()
    cut_map = {"3M": 90, "1Y": 365, "3Y": 365 * 3, "5Y": 365 * 5}
    if t_range in cut_map:
        df_plot = df_h[df_h["date"] >= max_d - pd.Timedelta(days=cut_map[t_range])].copy()
    else:
        df_plot = df_h.copy()

    ev_sub = df_ev[(df_ev["t0_date"] >= df_plot["date"].min()) & (df_ev["t0_date"] <= df_plot["date"].max())].merge(
        df_plot[["date", "adj_close"]], left_on="t0_date", right_on="date", how="inner"
    )

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.74, 0.26], vertical_spacing=0.05)
    fig.add_trace(
        go.Scatter(x=df_plot["date"], y=df_plot["adj_close"], mode="lines", name=f"{symbol} Split-Adj Close (LKR)", line=dict(color=THEME_COLORS["accent"], width=2)),
        row=1, col=1,
    )
    if show_aspi:
        cal_sub = df_cal[(df_cal["date"] >= df_plot["date"].min()) & (df_cal["date"] <= df_plot["date"].max())].sort_values("date")
        if not cal_sub.empty:
            scale = float(df_plot["adj_close"].iloc[0]) / float(cal_sub["aspi"].iloc[0])
            fig.add_trace(
                go.Scatter(x=cal_sub["date"], y=cal_sub["aspi"] * scale, mode="lines", name="ASPI (Rebased)", line=dict(color="#94A3B8", width=1.2, dash="dot")),
                row=1, col=1,
            )

    for cat, col in [("GOVERNMENT_POLICY", THEME_COLORS["policy"]), ("POLITICAL_ARREST", THEME_COLORS["arrest"]), ("ELECTION", THEME_COLORS["election"])]:
        ce = ev_sub[ev_sub["event_category"] == cat]
        if not ce.empty:
            fig.add_trace(
                go.Scatter(
                    x=ce["t0_date"], y=ce["adj_close"], mode="markers", name=cat,
                    marker=dict(color=col, size=8, line=dict(color="#FFFFFF", width=1)),
                    text=ce["event_title"],
                    hovertemplate="%{x|%Y-%m-%d}<br>LKR %{y:,.2f}<br>%{text}<extra></extra>",
                ),
                row=1, col=1,
            )

    fig.add_trace(
        go.Bar(x=df_plot["date"], y=df_plot["trading_volume"].fillna(0), name="Volume", marker_color="#334155"),
        row=2, col=1,
    )
    fig.update_layout(
        template="plotly_dark", paper_bgcolor=THEME_COLORS["bg"], plot_bgcolor=THEME_COLORS["card"],
        height=560, margin=dict(l=55, r=25, t=40, b=40), legend=dict(orientation="h", y=1.04),
    )
    fig.update_yaxes(title_text="Split-Adj Close (LKR)", row=1, col=1)
    fig.update_yaxes(title_text="Shares", row=2, col=1)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader(f"Observed Market-Model CARs for {symbol} Across Historical Political Events")
    df_imp = _load_stock_impacts_v2(symbol)
    if not df_imp.empty:
        disp = pd.DataFrame({
            "Event ID": df_imp["event_id"],
            "Event Date": pd.to_datetime(df_imp["event_date"]).dt.strftime("%Y-%m-%d"),
            "t0 Session": pd.to_datetime(df_imp["t0_date"]).dt.strftime("%Y-%m-%d"),
            "Category": df_imp["event_category"],
            "Stage": df_imp.get("event_stage", "None"),
            "Title": df_imp["event_title"],
            "CAR [-1,+1] (%)": (df_imp["car_mm_m1_p1"] * 100.0).round(2),
            "CAR [0,+1] (%)": (df_imp["car_mm_0_p1"] * 100.0).round(2),
            "CAR [0,+5] (%)": (df_imp["car_mm_0_p5"] * 100.0).round(2),
            "CAR [0,+21] (%)": (df_imp["car_mm_0_p21"] * 100.0).round(2),
        })
        st.dataframe(disp, use_container_width=True, hide_index=True)

    with st.expander("Showcase Figure: JKH.N0000 10:1 Split Adjustment & 2024 Presidential Election CAR", expanded=False):
        render_registry_chart("chart_20_event_explorer", key_prefix="sa")
