"""
app.py
CSE NewsPredict v2 — Streamlit Research & Forecasting Application.
Run locally with:
    .venv\\Scripts\\streamlit.exe run app.py --server.address 127.0.0.1 --server.port 8501
"""

import streamlit as st
from src.v2.ui_helpers import load_registry

st.set_page_config(
    page_title="CSE NewsPredict v2 | Quantitative Financial AI",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    .stApp {
        background-color: #0A0F1E;
        color: #E2E8F0;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    section[data-testid="stSidebar"] {
        background-color: #0F172A;
        border-right: 1px solid #1E293B;
    }
    div[data-testid="metric-container"] {
        background-color: #0F172A;
        border: 1px solid #1E293B;
        padding: 12px 16px;
        border-radius: 8px;
    }
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #0F172A;
        border: 1px solid #1E293B !important;
        border-radius: 8px;
        padding: 14px;
    }
    h1, h2, h3, h4 {
        color: #F8FAFC !important;
    }
</style>
""",
    unsafe_allow_html=True,
)

from views.overview import render_overview
from views.live_news import render_live_news
from views.top_stocks import render_top_stocks
from views.stock_analysis import render_stock_analysis
from views.news_prediction import render_news_prediction
from views.historical_events import render_historical_events
from views.prediction_tracker import render_prediction_tracker
from views.model_performance import render_model_performance
from views.methodology import render_methodology
from views.downloads import render_downloads

reg = load_registry()
meta = reg["run_metadata"]

if "nav_page" not in st.session_state:
    st.session_state["nav_page"] = "overview"

nav_options = {
    "overview": "01. Overview",
    "live_news": "02. Live News",
    "top_stocks": "03. Top 20 Stocks",
    "stock_analysis": "04. Stock Analysis",
    "news_prediction": "05. News Prediction",
    "historical_events": "06. Historical Events",
    "prediction_tracker": "07. Prediction Tracker",
    "model_performance": "08. Model Performance",
    "methodology": "09. Methodology",
    "downloads": "10. Downloads",
}

with st.sidebar:
    st.markdown("# CSE NewsPredict v2")
    st.caption("Colombo Stock Exchange (2000–2025)")
    st.caption("Rigorous Leakage-Free Rebuild")
    st.markdown("---")

    current_page = st.session_state["nav_page"]
    selected_key = st.radio(
        "Navigation",
        options=list(nav_options.keys()),
        format_func=lambda k: nav_options[k],
        index=list(nav_options.keys()).index(current_page) if current_page in nav_options else 0,
        label_visibility="collapsed",
    )
    if selected_key != st.session_state["nav_page"]:
        st.session_state["nav_page"] = selected_key
        st.rerun()

    st.markdown("---")
    st.caption(f"Git Commit: `{meta['git_commit']}`")
    st.caption(f"Config Hash: `{meta['config_hash']}`")
    st.caption("Single Source of Truth: `results/registry.json`")
    st.warning("Academic Prototype Only — Not Investment Advice", icon="⚠️")

page_routes = {
    "overview": render_overview,
    "live_news": render_live_news,
    "top_stocks": render_top_stocks,
    "stock_analysis": render_stock_analysis,
    "news_prediction": render_news_prediction,
    "historical_events": render_historical_events,
    "prediction_tracker": render_prediction_tracker,
    "model_performance": render_model_performance,
    "methodology": render_methodology,
    "downloads": render_downloads,
}

page_routes[st.session_state["nav_page"]]()
