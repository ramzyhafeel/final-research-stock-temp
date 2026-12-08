"""Phase 3: Master Event Table deduplication, clustering, stage standardization, and trading calendar alignment."""

from __future__ import annotations
import json
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd

from src.v2.config_loader import RAW_EVENTS_DIR, DATA_V2_DIR, REPORTS_DIR, GATES_DIR

# Exact semantic duplicate IDs verified in Phase 1 (keep primary, drop duplicate)
EXACT_DUPLICATE_DROP_MAP = {
    "EL-2000-0003": "EL-2000-0002",  # 2000-10-10 Parliamentary Election
    "GP-2001-0006": "GP-2001-0005",  # 2001-01-23 CBSL Floats LKR
    "EL-2001-0007": "EL-2001-0006",  # 2001-10-10 Parliament Dissolution
    "EL-2001-0009": "EL-2001-0008",  # 2001-12-05 Parliamentary Election
    "GP-2002-0009": "GP-2002-0008",  # 2002-02-22 Ceasefire Agreement
    "GP-2002-0011": "GP-2002-0010",  # 2002-03-22 2002 National Budget
    "EL-2004-0013": "EL-2004-0012",  # 2004-04-02 Parliamentary Election
}


def _standardize_category(raw_cat: str) -> str:
    c = str(raw_cat).strip().lower()
    if "policy" in c:
        return "GOVERNMENT_POLICY"
    if "arrest" in c:
        return "POLITICAL_ARREST"
    if "elect" in c:
        return "ELECTION"
    raise ValueError(f"Unknown category: {raw_cat}")


def _infer_election_type_and_stage(subcat: str, title: str, desc: str) -> Tuple[str, str]:
    txt = f"{subcat} {title}".lower()
    if "presidential" in txt or "president kumaratunga's term" in txt:
        etype = "Presidential"
    elif "provincial" in txt:
        etype = "Provincial"
    elif "local" in txt:
        etype = "Local"
    elif "parliament" in txt or "general election" in txt or "coalition" in txt:
        etype = "Parliamentary"
    else:
        etype = "Other"

    if any(k in txt for k in ["proclamation", "announc", "calls general", "gazette", "dissol", "prorog"]):
        stage = "Announcement_Dissolution"
    elif "nomination" in txt:
        stage = "Nomination"
    elif "postpon" in txt:
        stage = "Postponement"
    elif any(k in txt for k in ["supreme court", "withdraw", "crisis"]):
        stage = "Crisis_Ruling"
    elif any(k in txt for k in ["wins", "result", "re-elected", "defeats", "retains", "sweeps", "secures", "polling", "election"]):
        stage = "Polling_Result"
    else:
        stage = "Polling_Result"
    return etype, stage


def _infer_non_election_stage(category: str, subcat: str, title: str) -> str:
    txt = f"{subcat} {title}".lower()
    if category == "GOVERNMENT_POLICY":
        if "budget" in txt or "fiscal" in txt:
            return "Fiscal_Budget"
        if "tax" in txt or "levy" in txt or "vat" in txt:
            return "Tax_Policy"
        if any(k in txt for k in ["monetary", "rate", "rupee", "fx", "exchange", "devaluat", "imf", "debt", "bailout", "floats"]):
            return "Monetary_FX_Debt"
        if any(k in txt for k in ["constitutional", "amendment", "dismiss", "resign", "crisis", "emergency", "ceasefire"]):
            return "Constitutional_Political"
        return "Trade_Regulatory"
    if category == "POLITICAL_ARREST":
        if any(k in txt for k in ["pardon", "release", "clemency", "bail"]):
            return "Court_Verdict_Release"
        if any(k in txt for k in ["sentenc", "convict", "court martial", "imprisonment"]):
            return "Court_Verdict_Release"
        if "remand" in txt:
            return "Remand_Custody"
        return "Arrest_Detention"
    return "Other"


def build_master_events_and_align() -> Dict[str, Any]:
    df_raw = pd.read_csv(RAW_EVENTS_DIR / "Master_Events.csv", low_memory=False)
    df_cal = pd.read_parquet(DATA_V2_DIR / "trading_calendar.parquet")
    df_cal["date"] = pd.to_datetime(df_cal["date"])
    cal_dates = df_cal["date"].values  # sorted numpy datetime64

    # Log and drop exact semantic duplicates
    dedup_rows = []
    for drop_id, keep_id in EXACT_DUPLICATE_DROP_MAP.items():
        r_drop = df_raw[df_raw["Event_ID"] == drop_id]
        r_keep = df_raw[df_raw["Event_ID"] == keep_id]
        if not r_drop.empty:
            dedup_rows.append({
                "dropped_event_id": drop_id,
                "kept_event_id": keep_id,
                "event_date": str(r_drop["Primary_Event_Date"].iloc[0]),
                "dropped_title": str(r_drop["Event_Title"].iloc[0]),
                "kept_title": str(r_keep["Event_Title"].iloc[0]) if not r_keep.empty else "",
                "reason": "Exact same real-world event on identical date",
            })
    pd.DataFrame(dedup_rows).to_csv(REPORTS_DIR / "v2_event_dedup_log.csv", index=False)

    df = df_raw[~df_raw["Event_ID"].isin(EXACT_DUPLICATE_DROP_MAP.keys())].copy()
    df["event_date_dt"] = pd.to_datetime(df["Primary_Event_Date"])
    df = df.sort_values(["event_date_dt", "Event_ID"]).reset_index(drop=True)

    records: List[Dict[str, Any]] = []
    for _, row in df.iterrows():
        cat = _standardize_category(row["Category"])
        subcat = str(row["Subcategory"]).strip()
        title = str(row["Event_Title"]).strip()
        desc = str(row["Event_Description"]).strip()

        if cat == "ELECTION":
            etype, stage = _infer_election_type_and_stage(subcat, title, desc)
        else:
            etype = "N/A"
            stage = _infer_non_election_stage(cat, subcat, title)

        # Conservative Rule B: strictly next trading session > event_date (date-only events)
        ev_np = np.datetime64(row["event_date_dt"].to_datetime64())
        idx_b = int(np.searchsorted(cal_dates, ev_np, side="right"))
        idx_a = int(np.searchsorted(cal_dates, ev_np, side="left"))

        if idx_b >= len(df_cal):
            continue

        t0_b_dt = pd.Timestamp(cal_dates[idx_b])
        t_minus_1_dt = pd.Timestamp(cal_dates[idx_b - 1]) if idx_b >= 1 else pd.NaT
        gap_b = int((t0_b_dt - row["event_date_dt"]).days)

        t0_a_dt = pd.Timestamp(cal_dates[idx_a]) if idx_a < len(df_cal) else pd.NaT
        gap_a = int((t0_a_dt - row["event_date_dt"]).days) if pd.notna(t0_a_dt) else -1

        # Pre-scheduled flag: only Polling_Result for Presidential/Parliamentary/Provincial/Local elections
        # (Unscheduled arrests, sudden dissolutions, and emergency policies are False)
        is_pre_scheduled = bool(cat == "ELECTION" and stage == "Polling_Result")

        records.append({
            "event_id": str(row["Event_ID"]).strip(),
            "event_date": row["event_date_dt"],
            "event_date_str": row["event_date_dt"].strftime("%Y-%m-%d"),
            "event_category": cat,
            "event_subcategory": subcat,
            "election_type": etype,
            "event_stage": stage,
            "event_title": title,
            "event_description": desc,
            "date_precision": "DATE_ONLY",
            "is_pre_scheduled": is_pre_scheduled,
            "unexpectedness": str(row.get("Unexpectedness", "")).strip(),
            "ex_ante_direction": str(row.get("Ex_Ante_Direction", "")).strip(),
            "is_high_significance": int(row.get("Is_High_Significance", 0) or 0),
            "is_government_change": int(row.get("Is_Government_Change", 0) or 0),
            "is_economic_crisis_related": int(row.get("Is_Economic_Crisis_Related", 0) or 0),
            "is_protest_related": int(row.get("Is_Protest_Related", 0) or 0),
            "source_1_name": str(row.get("Source_1_Name", "")).strip(),
            "source_1_url": str(row.get("Source_1_URL", "")).strip(),
            "source_quality": str(row.get("Source_Quality", "")).strip(),
            # Primary conservative alignment (Rule B: t0 strictly after event_date)
            "t0_session_idx": idx_b,
            "t0_date": t0_b_dt,
            "t0_date_str": t0_b_dt.strftime("%Y-%m-%d"),
            "t_minus_1_session_idx": idx_b - 1,
            "t_minus_1_date": t_minus_1_dt,
            "t_minus_1_date_str": t_minus_1_dt.strftime("%Y-%m-%d") if pd.notna(t_minus_1_dt) else None,
            "reaction_gap_days": gap_b,
            # Sensitivity alignment (Rule A: t0 >= event_date)
            "rule_a_t0_session_idx": idx_a,
            "rule_a_t0_date_str": t0_a_dt.strftime("%Y-%m-%d") if pd.notna(t0_a_dt) else None,
            "rule_a_reaction_gap_days": gap_a,
            "alignment_rule": "CONSERVATIVE_NEXT_SESSION_GT_EVENT_DATE",
        })

    df_out = pd.DataFrame(records).sort_values(["t0_session_idx", "event_date", "event_id"]).reset_index(drop=True)

    # Assign stable event_cluster_id: events with t0_session_idx within <= 3 trading sessions share a cluster
    cluster_ids: List[str] = []
    cluster_num = 0
    prev_idx = -999
    for s_idx in df_out["t0_session_idx"]:
        if s_idx - prev_idx > 3:
            cluster_num += 1
        cluster_ids.append(f"CLU-{cluster_num:03d}")
        prev_idx = int(s_idx)
    df_out["event_cluster_id"] = cluster_ids
    cluster_sizes = df_out["event_cluster_id"].value_counts().to_dict()
    df_out["cluster_size"] = df_out["event_cluster_id"].map(cluster_sizes)

    # Add convenience horizon dates under Rule B
    cal_dates_ts = df_cal["date"].dt.strftime("%Y-%m-%d").tolist()
    for h in [-21, -5, -1, 1, 2, 5, 7, 10, 21]:
        col = f"t_plus_{h}_date_str" if h > 0 else f"t_minus_{abs(h)}_date_str"
        df_out[col] = [
            cal_dates_ts[idx + h] if 0 <= idx + h < len(cal_dates_ts) else None
            for idx in df_out["t0_session_idx"]
        ]

    df_out.to_parquet(DATA_V2_DIR / "master_events.parquet", index=False)
    df_out.to_parquet(DATA_V2_DIR / "aligned_events.parquet", index=False)
    df_out.to_csv(REPORTS_DIR / "v2_master_events.csv", index=False)

    summary = {
        "phase": 3,
        "gate": "GATE_03_EVENTS",
        "raw_events_count": int(len(df_raw)),
        "exact_duplicates_dropped": int(len(dedup_rows)),
        "master_events_count": int(len(df_out)),
        "unique_event_dates": int(df_out["event_date_str"].nunique()),
        "unique_t0_sessions": int(df_out["t0_date_str"].nunique()),
        "unique_clusters": int(df_out["event_cluster_id"].nunique()),
        "multi_event_clusters": int(sum(1 for v in cluster_sizes.values() if v > 1)),
        "date_range": [str(df_out["event_date"].min().date()), str(df_out["event_date"].max().date())],
        "category_counts": {str(k): int(v) for k, v in df_out["event_category"].value_counts().items()},
        "election_type_counts": {str(k): int(v) for k, v in df_out[df_out["event_category"] == "ELECTION"]["election_type"].value_counts().items()},
        "election_stage_counts": {str(k): int(v) for k, v in df_out[df_out["event_category"] == "ELECTION"]["event_stage"].value_counts().items()},
        "reaction_gap_rule_b_conservative": {str(k): int(v) for k, v in df_out["reaction_gap_days"].value_counts().sort_index().items()},
        "reaction_gap_rule_a_sensitivity": {str(k): int(v) for k, v in df_out["rule_a_reaction_gap_days"].value_counts().sort_index().items()},
    }
    with open(REPORTS_DIR / "v2_phase3_events.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    res = build_master_events_and_align()
    print(json.dumps(res, indent=2))
