"""Shared Single-Source-of-Truth UI Helpers for CSE NewsPredict v2."""

from __future__ import annotations
import json
from pathlib import Path
from typing import Any, Dict, List
import pandas as pd
import plotly.io as pio
import streamlit as st

from src.v2.config_loader import DATA_V2_DIR, FIGURES_DIR, RESULTS_DIR

THEME_COLORS = {
    "policy": "#F97316",
    "arrest": "#EF4444",
    "election": "#3B82F6",
    "up": "#10B981",
    "down": "#F43F5E",
    "accent": "#38BDF8",
    "bg": "#0A0F1E",
    "card": "#0F172A",
}


@st.cache_data(show_spinner=False)
def load_registry() -> Dict[str, Any]:
    return json.loads((RESULTS_DIR / "registry.json").read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_charts_catalog() -> Dict[str, Dict[str, Any]]:
    items = json.loads((FIGURES_DIR / "charts_catalog.json").read_text(encoding="utf-8"))
    return {it["chart_id"]: it for it in items}


@st.cache_data(show_spinner=False)
def load_selected_stocks_df() -> pd.DataFrame:
    return pd.DataFrame(json.loads((DATA_V2_DIR / "selected_stocks.json").read_text(encoding="utf-8")))


@st.cache_data(show_spinner=False)
def load_master_events_df() -> pd.DataFrame:
    return pd.read_parquet(DATA_V2_DIR / "master_events.parquet")


@st.cache_data(show_spinner=False)
def load_trading_calendar_df() -> pd.DataFrame:
    return pd.read_parquet(DATA_V2_DIR / "trading_calendar.parquet")


def render_registry_chart(chart_id: str, key_prefix: str = "") -> None:
    """Renders a chart directly from reports/figures_v2 JSON + displays how_to_read, takeaway, and CSV/PNG downloads."""
    cat = load_charts_catalog()
    meta = cat.get(chart_id)
    if not meta:
        st.warning(f"Chart `{chart_id}` missing from catalog.")
        return

    json_path = FIGURES_DIR / meta["json_file"]
    fig = pio.from_json(json_path.read_text(encoding="utf-8"))
    st.plotly_chart(fig, use_container_width=True, key=f"{key_prefix}_{chart_id}")

    with st.container(border=True):
        st.markdown(f"**How to Read:** {meta['how_to_read']}")
        st.markdown(f"**Key Takeaway:** {meta['takeaway']}")
        c1, c2, _ = st.columns([1, 1, 2])
        csv_p = FIGURES_DIR / meta["csv_file"]
        png_p = FIGURES_DIR / meta["png_file"]
        if csv_p.exists():
            c1.download_button(
                "Download Chart Data (CSV)",
                data=csv_p.read_bytes(),
                file_name=meta["csv_file"],
                mime="text/csv",
                key=f"dl_csv_{key_prefix}_{chart_id}",
                use_container_width=True,
            )
        if png_p.exists():
            c2.download_button(
                "Download High-Res Chart (PNG)",
                data=png_p.read_bytes(),
                file_name=meta["png_file"],
                mime="image/png",
                key=f"dl_png_{key_prefix}_{chart_id}",
                use_container_width=True,
            )


def render_academic_disclaimer_banner() -> None:
    st.caption(
        "Academic Research Prototype Only — Not Investment Advice. Forecasts exhibit small positive out-of-sample "
        "return signal (+0.0331 OOS R² at h=5) dominated by short-horizon market volatility; long/flat trading net of "
        "1.12% CSE round-trip transaction costs does not outperform buy-and-hold."
    )
