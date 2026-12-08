"""Page 07 — Prediction Tracker & Real SQLite Audit Log."""

import json
import pandas as pd
import streamlit as st
from src.v2.prediction_tracker import (
    get_v2_predictions,
    resolve_matured_v2_predictions,
    seed_initial_replay_audit_entries,
)


def render_prediction_tracker() -> None:
    st.markdown("## Prediction Tracker & Immutable Audit Trail")
    st.caption("Logs real v2 forecasts (never synthetic snapshots) with config hash, git commit, conformal bounds, and realized evaluation upon horizon maturity.")

    seed_initial_replay_audit_entries()
    c_btn, _ = st.columns([1, 3])
    if c_btn.button("Resolve Matured Predictions vs Cleaned CSE Prices", type="primary"):
        n_res = resolve_matured_v2_predictions()
        st.success(f"Evaluated pending forecasts against real `adj_close`: {n_res} matured.")
        st.rerun()

    rows = get_v2_predictions(limit=250)
    if not rows:
        st.info("No v2 predictions logged yet. Run a forecast on Page 05 with 'Log forecast to Prediction Tracker' checked.")
        return

    df = pd.DataFrame(rows)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Logged Forecasts", len(df))
    k2.metric("Matured & Evaluated", int((df["prediction_status"] == "MATURED").sum()))
    k3.metric("Pending Maturity", int((df["prediction_status"] == "PENDING").sum()))
    k4.metric("Abstention Flagged", int((df["abstained"] == 1).sum()))

    st.markdown("---")
    disp_cols = [
        "prediction_id", "mode", "stock_symbol", "origin_date", "horizon",
        "baseline_close", "predicted_pct_ret", "predicted_price", "prob_up_calibrated",
        "actual_log_ret", "direction_correct", "reliability_badge", "prediction_status",
    ]
    st.dataframe(df[[c for c in disp_cols if c in df.columns]], use_container_width=True, hide_index=True)

    st.subheader("Detailed Provenance & Conformal Audit Record")
    sel_id = st.selectbox("Inspect Prediction ID:", df["prediction_id"].tolist())
    row = df[df["prediction_id"] == sel_id].iloc[0]
    with st.container(border=True):
        st.markdown(f"**{row['prediction_id']}** | `{row['stock_symbol']}` | Mode: `{row['mode']}`")
        st.write(f"**Headline / Event:** {row.get('headline', '')} (`{row.get('event_category', '')}` / `{row.get('event_stage', '')}`)")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Baseline Close", f"LKR {float(row['baseline_close']):,.2f}")
        m2.metric("Pred Return (h={0})".format(int(row["horizon"])), f"{float(row['predicted_pct_ret']):+.3f}%", f"P(UP)={float(row['prob_up_calibrated'])*100:.1f}%")
        m3.metric("95% Conformal Band", f"[{float(row['ci95_ret_lo']):+.2f}%, {float(row['ci95_ret_hi']):+.2f}%]")
        m4.metric("Status", str(row["prediction_status"]))
        if row.get("abstain_reason"):
            st.warning(f"Abstention Note: {row['abstain_reason']}")
        st.caption(f"Provenance -> Model: `{row['model_version']}` | Git: `{row.get('git_commit', '')}` | Config Hash: `{row.get('config_hash', '')}`")
        if row.get("feature_snapshot_json"):
            st.json(json.loads(row["feature_snapshot_json"]))
