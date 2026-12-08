"""Page 06 — Historical Political Events Archive, Clustering & Event-Study Reactions."""

import pandas as pd
import streamlit as st
from src.v2.ui_helpers import load_master_events_df, load_registry, render_registry_chart


def render_historical_events() -> None:
    reg = load_registry()
    de = reg["data_and_events"]
    ev_s = reg["event_study"]
    hl_all = [r for r in ev_s["headline_0_5"] if r["slice_group"] == "ALL"][0]
    df_ev = load_master_events_df().sort_values("event_date", ascending=False)

    st.markdown("## Historical Sri Lankan Political Events Archive (2000–2025)")
    st.caption(
        f"Canonical deduplicated event table: **{de['master_events_count']}** unique events across **{de['unique_clusters']}** trading clusters "
        f"({de['exact_duplicates_dropped']} exact duplicates removed from {de['raw_events_count']} raw records)."
    )

    k1, k2, k3, k4 = st.columns(4)
    cats = de["event_category_counts"]
    k1.metric("Government Policy", f"{cats.get('GOVERNMENT_POLICY', 0)} events")
    k2.metric("Political Arrests", f"{cats.get('POLITICAL_ARREST', 0)} events")
    k3.metric("Elections (4 Types)", f"{cats.get('ELECTION', 0)} events", f"Pres:{de['election_type_counts'].get('Presidential',0)} Parl:{de['election_type_counts'].get('Parliamentary',0)} Prov:{de['election_type_counts'].get('Provincial',0)} Loc:{de['election_type_counts'].get('Local',0)}")
    k4.metric("Headline [0,+5] CAAR", f"{hl_all['caar_pct']:+.2f}%", f"Placebo FDR p={hl_all['p_placebo_fdr']:.3f}")

    t1, t2, t3 = st.tabs(["Election CAAR Curves (Chart 05)", "Type × Stage Heatmap (Chart 06)", "Market-Reaction Gap Rule B vs A (Chart 04)"])
    with t1:
        render_registry_chart("chart_05_caar_curves", key_prefix="he")
    with t2:
        render_registry_chart("chart_06_caar_heatmap", key_prefix="he")
    with t3:
        render_registry_chart("chart_04_reaction_gap", key_prefix="he")

    st.markdown("---")
    st.subheader("Search & Inspect Master Event Registry")
    f1, f2, f3 = st.columns(3)
    cat_f = f1.selectbox("Category", ["ALL", "GOVERNMENT_POLICY", "POLITICAL_ARREST", "ELECTION"])
    df_ev["year"] = pd.to_datetime(df_ev["event_date"]).dt.year
    yrs = ["ALL"] + [str(y) for y in sorted(df_ev["year"].unique(), reverse=True)]
    yr_f = f2.selectbox("Year", yrs)
    kw_f = f3.text_input("Keyword Filter", placeholder="IMF, VAT, Presidential, Dissolution...")

    sub = df_ev.copy()
    if cat_f != "ALL":
        sub = sub[sub["event_category"] == cat_f]
    if yr_f != "ALL":
        sub = sub[sub["year"] == int(yr_f)]
    if kw_f:
        k = kw_f.lower()
        sub = sub[sub.apply(lambda r: k in f"{r['event_title']} {r.get('event_description', '')}".lower(), axis=1)]

    disp = pd.DataFrame({
        "Event ID": sub["event_id"],
        "Cluster ID": sub["event_cluster_id"],
        "Raw Date": pd.to_datetime(sub["event_date"]).dt.strftime("%Y-%m-%d"),
        "Effective t0": pd.to_datetime(sub["t0_date"]).dt.strftime("%Y-%m-%d"),
        "Gap (Days)": sub["reaction_gap_days"].astype(int),
        "Category": sub["event_category"],
        "Type": sub.get("election_type", "None"),
        "Stage": sub.get("event_stage", "None"),
        "Title": sub["event_title"],
        "Source": sub.get("source_1_name", ""),
    })
    st.write(f"Showing **{len(disp)}** / {len(df_ev)} master events:")
    st.dataframe(disp, use_container_width=True, hide_index=True)
