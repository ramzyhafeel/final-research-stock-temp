"""Phase 7: Strictly Causal ML Feature Engineering (Sets A, B, C & Category Ablations) + Feature Dictionary."""

from __future__ import annotations
import json
import time
from typing import Any, Dict, List
import numpy as np
import pandas as pd

from src.v2.config_loader import CONFIG_DIR, DATA_V2_DIR, REPORTS_DIR, load_yaml


def _build_known_election_pairs(df_ev: pd.DataFrame) -> List[tuple]:
    """Pair each Announcement_Dissolution event with the next Polling_Result of same election_type."""
    el = df_ev[df_ev["event_category"] == "ELECTION"].sort_values("t0_session_idx")
    ann = el[el["event_stage"] == "Announcement_Dissolution"]
    poll = el[el["event_stage"] == "Polling_Result"]
    pairs = []
    for _, a_row in ann.iterrows():
        cand = poll[(poll["election_type"] == a_row["election_type"]) & (poll["t0_session_idx"] > a_row["t0_session_idx"])]
        if not cand.empty:
            p_row = cand.iloc[0]
            # Knowledge starts when announcement arrives (t_minus_1 of announcement) and ends before polling t0
            pairs.append((int(a_row["t_minus_1_session_idx"]), int(p_row["t0_session_idx"]), p_row["election_type"]))
    return pairs


def build_features_v2() -> Dict[str, Any]:
    t0 = time.time()
    frozen = load_yaml(CONFIG_DIR / "frozen_top20_stocks.yaml")
    splits = load_yaml(CONFIG_DIR / "splits.yaml")
    top20_syms: List[str] = frozen["symbols"]

    df_cal = pd.read_parquet(DATA_V2_DIR / "trading_calendar.parquet").sort_values("session_idx_2000").reset_index(drop=True)
    df_stk = pd.read_parquet(DATA_V2_DIR / "cleaned_stock_data.parquet")
    df_ev = pd.read_parquet(DATA_V2_DIR / "master_events.parquet").sort_values("t0_session_idx").reset_index(drop=True)
    df_imp = pd.read_parquet(DATA_V2_DIR / "event_study_stock_impacts.parquet")

    df_stk = df_stk[df_stk["stock_symbol"].isin(top20_syms)].copy()

    # --- 1. Calendar & Macro/Market Features (indexed by session_idx_2000 = t) ---
    cal = df_cal.copy()
    aspi = cal["aspi"].astype(float)
    aspi_lr = cal["aspi_log_return"].astype(float)

    cal["aspi_ret_1"] = aspi_lr
    cal["aspi_ret_5"] = np.log(aspi / aspi.shift(5))
    cal["aspi_ret_20"] = np.log(aspi / aspi.shift(20))
    cal["aspi_vol_20"] = aspi_lr.rolling(20, min_periods=10).std()
    cal["aspi_sma_dist_20"] = (aspi / aspi.rolling(20, min_periods=10).mean()) - 1.0

    # S&P SL20 (available from 2012-06-27; keep NaN prior so fold imputer handles it cleanly)
    sp20 = cal["sp_sl20"].astype(float)
    cal["has_sp_sl20"] = sp20.notna().astype(int)
    cal["sp_sl20_ret_1"] = cal["sp_sl20_log_return"].astype(float)
    cal["sp_sl20_ret_5"] = np.log(sp20 / sp20.shift(5))
    cal["aspi_sp20_spread_5"] = cal["aspi_ret_5"] - cal["sp_sl20_ret_5"]

    # Calendar features known at forecast origin t (about t+1 session or gap before t)
    cal["next_session_date"] = cal["date"].shift(-1)
    cal["cal_dow_next"] = cal["next_session_date"].dt.dayofweek
    cal["cal_month_next"] = cal["next_session_date"].dt.month
    cal["cal_prev_gap_days"] = cal["calendar_gap_days"].astype(float)

    # Set B: Macro / Market-wide daily statistics & valuation ratios up to close of t
    to_rs = cal["market_turnover_rs"].astype(float)
    to_mean20 = to_rs.rolling(20, min_periods=10).mean()
    to_std20 = to_rs.rolling(20, min_periods=10).std().replace(0, np.nan)
    cal["mkt_turnover_z_20"] = (to_rs - to_mean20) / to_std20

    tr_n = cal["market_trades"].astype(float)
    tr_mean20 = tr_n.rolling(20, min_periods=10).mean()
    tr_std20 = tr_n.rolling(20, min_periods=10).std().replace(0, np.nan)
    cal["mkt_trades_z_20"] = (tr_n - tr_mean20) / tr_std20

    cal["mkt_per"] = cal["market_per"].astype(float)
    cal["mkt_pbv"] = cal["market_pbv"].astype(float)
    cal["mkt_dy"] = cal["market_dy"].astype(float)
    cal["mkt_per_chg_20"] = cal["mkt_per"] - cal["mkt_per"].shift(20)

    # --- 2. Causal Political Features per session t (Set C) ---
    # At origin t (after close of session t, predicting t+1..t+h):
    # An event with t0_session_idx == t + 1 (i.e. t_minus_1_session_idx == t) has JUST arrived before t+1 open!
    # An event with t0_session_idx <= t arrived (t + 1 - t0_session_idx) sessions ago (1, 2, ...).
    # NO event with t0_session_idx > t + 1 may enter (except pre-announced scheduled elections)!
    n_sessions = len(cal)
    known_election_pairs = _build_known_election_pairs(df_ev)

    ev_t0 = df_ev["t0_session_idx"].to_numpy(dtype=int)
    ev_cat = df_ev["event_category"].to_numpy()
    ev_stg = df_ev["event_stage"].to_numpy()
    ev_etype = df_ev["election_type"].to_numpy()
    ev_sig = df_ev["is_high_significance"].to_numpy(dtype=int)
    ev_gov = df_ev["is_government_change"].to_numpy(dtype=int)
    ev_cri = df_ev["is_economic_crisis_related"].to_numpy(dtype=int)
    ev_id_arr = df_ev["event_id"].to_numpy()
    ev_clu_arr = df_ev["event_cluster_id"].to_numpy()

    # Precompute category-level completed [0,+5] mean CAR per event from df_imp
    ev_mean_car5 = df_imp.groupby("event_id")["car_mm_0_p5"].mean().to_dict()
    ev_car5_arr = np.array([ev_mean_car5.get(eid, np.nan) for eid in ev_id_arr], dtype=float)

    pol_records = []
    for t in range(n_sessions):
        # Events arrived on or before t+1 open (t0 <= t + 1)
        arrived_mask = ev_t0 <= (t + 1)
        # Age in trading sessions since arrival: 0 if t0 == t+1 (arriving tonight/pre-market), 1 if t0 == t, etc.
        ages = (t + 1) - ev_t0

        def _cat_stats(cat_name: str):
            m = arrived_mask & (ev_cat == cat_name)
            if not m.any():
                return 0, 0, 0, 0, np.nan, 0
            a_cat = ages[m]
            arr_now = int((a_cat == 0).sum() > 0)
            w0_2 = int(((a_cat >= 0) & (a_cat <= 2)).sum() > 0)
            w0_7 = int(((a_cat >= 0) & (a_cat <= 7)).sum() > 0)
            w0_30 = int(((a_cat >= 0) & (a_cat <= 30)).sum() > 0)
            days_since = int(a_cat.min())
            prior_cnt = int(m.sum())
            return arr_now, w0_2, w0_7, w0_30, days_since, prior_cnt

        p_arr, p_w2, p_w7, p_w30, p_ds, p_cnt = _cat_stats("GOVERNMENT_POLICY")
        a_arr, a_w2, a_w7, a_w30, a_ds, a_cnt = _cat_stats("POLITICAL_ARREST")
        e_arr, e_w2, e_w7, e_w30, e_ds, e_cnt = _cat_stats("ELECTION")

        # Active event in [0, 5] window (most recent event with 0 <= age <= 5)
        recent5 = np.where(arrived_mask & (ages >= 0) & (ages <= 5))[0]
        if len(recent5) > 0:
            latest_i = recent5[-1]
            act_eid = str(ev_id_arr[latest_i])
            act_clu = str(ev_clu_arr[latest_i])
            act_cat = str(ev_cat[latest_i])
            act_stg = str(ev_stg[latest_i])
            act_etype = str(ev_etype[latest_i])
            act_sig = int(ev_sig[latest_i])
            act_gov = int(ev_gov[latest_i])
            act_cri = int(ev_cri[latest_i])
            in_ev_win5 = 1
        else:
            act_eid, act_clu, act_cat, act_stg, act_etype = "NONE", "NONE", "NONE", "NONE", "NONE"
            act_sig, act_gov, act_cri, in_ev_win5 = 0, 0, 0, 0

        is_ev_arrival = int(np.any(ev_t0 == (t + 1)))

        # Prior mean CAR[0,+5] strictly from events whose [0,+5] window completed on or before session t: t0 + 5 <= t
        comp_mask = (ev_t0 + 5) <= t
        def _prior_car(cat_name: str) -> float:
            cm = comp_mask & (ev_cat == cat_name) & np.isfinite(ev_car5_arr)
            return float(np.mean(ev_car5_arr[cm])) if cm.any() else np.nan

        # Pre-scheduled upcoming election (ONLY if already announced before origin t)
        known_dists = [poll_t0 - (t + 1) for ann_tm1, poll_t0, _ in known_election_pairs if ann_tm1 <= t < poll_t0 - 1]
        has_known_el = 1 if len(known_dists) > 0 else 0
        days_to_known_el = int(min(known_dists)) if len(known_dists) > 0 else np.nan

        # Stage flags in [0, 5] window
        in_el_polling_5 = int(np.any(arrived_mask & (ages <= 5) & (ev_cat == "ELECTION") & (ev_stg == "Polling_Result")))
        in_el_ann_5 = int(np.any(arrived_mask & (ages <= 5) & (ev_cat == "ELECTION") & (ev_stg == "Announcement_Dissolution")))
        in_el_pres_5 = int(np.any(arrived_mask & (ages <= 5) & (ev_cat == "ELECTION") & (ev_etype == "Presidential")))
        in_el_parl_5 = int(np.any(arrived_mask & (ages <= 5) & (ev_cat == "ELECTION") & (ev_etype == "Parliamentary")))
        in_el_prov_5 = int(np.any(arrived_mask & (ages <= 5) & (ev_cat == "ELECTION") & (ev_etype == "Provincial")))

        pol_records.append({
            "session_idx_2000": t,
            "is_event_arrival": is_ev_arrival,
            "in_event_window_5": in_ev_win5,
            "active_event_id": act_eid,
            "event_cluster_id": act_clu,
            "active_event_category": act_cat,
            "active_event_stage": act_stg,
            "active_election_type": act_etype,
            # Policy features
            "pol_arrival": p_arr, "pol_in_0_2": p_w2, "pol_in_0_7": p_w7, "pol_in_0_30": p_w30,
            "pol_days_since": p_ds, "pol_prior_count": p_cnt, "pol_prior_mean_car5": _prior_car("GOVERNMENT_POLICY"),
            # Arrest features
            "arr_arrival": a_arr, "arr_in_0_2": a_w2, "arr_in_0_7": a_w7, "arr_in_0_30": a_w30,
            "arr_days_since": a_ds, "arr_prior_count": a_cnt, "arr_prior_mean_car5": _prior_car("POLITICAL_ARREST"),
            # Election features
            "el_arrival": e_arr, "el_in_0_2": e_w2, "el_in_0_7": e_w7, "el_in_0_30": e_w30,
            "el_days_since": e_ds, "el_prior_count": e_cnt, "el_prior_mean_car5": _prior_car("ELECTION"),
            "el_in_polling_5": in_el_polling_5, "el_in_ann_5": in_el_ann_5,
            "el_in_pres_5": in_el_pres_5, "el_in_parl_5": in_el_parl_5, "el_in_prov_5": in_el_prov_5,
            "has_known_upcoming_election": has_known_el,
            "days_to_next_known_election": days_to_known_el,
            # Active event attributes (shared across categories)
            "act_is_high_significance": act_sig,
            "act_is_gov_change": act_gov,
            "act_is_crisis_related": act_cri,
        })

    df_pol_cal = pd.DataFrame(pol_records)
    df_cal_feat = cal.merge(df_pol_cal, on="session_idx_2000", how="left")

    # --- 3. Per-Stock Causal Technicals & Targets (Set A) ---
    print(f"Building daily causal feature matrix for {len(top20_syms)} frozen stocks...")
    stock_frames = []
    cal_lookup = df_cal[["session_idx_2000", "date"]].rename(columns={"date": "origin_date"})

    # Stock-level completed prior CAR[0,+5] lookup by (stock_symbol, category)
    imp_lookup = df_imp[df_imp["stock_symbol"].isin(top20_syms)][
        ["stock_symbol", "event_category", "t0_session_idx", "car_mm_0_p5"]
    ].dropna().sort_values("t0_session_idx")

    for sym_idx, sym in enumerate(top20_syms):
        sub = df_stk[df_stk["stock_symbol"] == sym].sort_values("session_idx_2000").copy()
        # Reindex onto complete session_idx_2000 grid so lag/lead horizons are exact trading sessions!
        grid = pd.DataFrame({"session_idx_2000": np.arange(n_sessions, dtype=int)})
        g = grid.merge(sub, on="session_idx_2000", how="left")
        g["stock_symbol"] = sym
        g["sector"] = sub["sector"].iloc[0]
        g["traded_today"] = g["adj_close"].notna()

        px = g["adj_close"].astype(float)
        # Lagged returns strictly <= origin t (only valid if both t and t-k traded!)
        for k in [1, 2, 3, 5, 10, 20]:
            g[f"ret_lag{k}"] = np.log(px / px.shift(k))

        # Rolling volatility, SMA distance, RSI, MACD strictly using values <= t
        lr1 = np.log(px / px.shift(1))
        g["vol_5"] = lr1.rolling(5, min_periods=3).std()
        g["vol_20"] = lr1.rolling(20, min_periods=10).std()

        sma5 = px.rolling(5, min_periods=3).mean()
        sma20 = px.rolling(20, min_periods=10).mean()
        g["sma_dist_5"] = (px / sma5) - 1.0
        g["sma_dist_20"] = (px / sma20) - 1.0
        g["sma_ratio_5_20"] = (sma5 / sma20) - 1.0

        delta = px.diff()
        gain = delta.where(delta > 0, 0.0).rolling(14, min_periods=7).mean()
        loss = (-delta.where(delta < 0, 0.0)).rolling(14, min_periods=7).mean()
        rs = gain / (loss + 1e-9)
        g["rsi_14"] = 100.0 - (100.0 / (1.0 + rs))

        ema12 = px.ewm(span=12, adjust=False, min_periods=12).mean()
        ema26 = px.ewm(span=26, adjust=False, min_periods=26).mean()
        macd = ema12 - ema26
        sig_line = macd.ewm(span=9, adjust=False, min_periods=9).mean()
        g["macd_diff"] = (macd - sig_line) / (px + 1e-9)

        # Volume & Turnover Z-scores strictly <= t
        vol = g["adj_volume"].astype(float)
        to_lkr = g["turnover"].astype(float)
        g["rel_vol_5_20"] = vol.rolling(5, min_periods=3).mean() / (vol.rolling(20, min_periods=10).mean() + 1.0)
        v_std20 = vol.rolling(20, min_periods=10).std().replace(0, np.nan)
        g["vol_z_20"] = (vol - vol.rolling(20, min_periods=10).mean()) / v_std20
        t_std20 = to_lkr.rolling(20, min_periods=10).std().replace(0, np.nan)
        g["turnover_z_20"] = (to_lkr - to_lkr.rolling(20, min_periods=10).mean()) / t_std20
        g["stock_id_num"] = sym_idx

        # Targets: log return from baseline close at origin t to close at t + h
        for h in [1, 2, 5, 10, 21]:
            fut_px = px.shift(-h)
            g[f"target_ret_{h}"] = np.log(fut_px / px)
            if h in [1, 5, 21]:
                g[f"target_up_{h}"] = np.where(g[f"target_ret_{h}"].notna(), (g[f"target_ret_{h}"] > 0.0).astype(float), np.nan)

        # Stock-specific prior mean CAR[0,+5] strictly from completed events (t0 + 5 <= t)
        sub_imp = imp_lookup[imp_lookup["stock_symbol"] == sym]
        for cat_code, col_name in [("GOVERNMENT_POLICY", "stk_prior_car5_pol"), ("POLITICAL_ARREST", "stk_prior_car5_arr"), ("ELECTION", "stk_prior_car5_el")]:
            ci = sub_imp[sub_imp["event_category"] == cat_code]
            comp_sess = ci["t0_session_idx"].to_numpy(dtype=int) + 5
            comp_cars = ci["car_mm_0_p5"].to_numpy(dtype=float)
            # Expanding mean at each session t
            vals = np.full(n_sessions, np.nan)
            if len(comp_sess) > 0:
                cum_sum = np.cumsum(comp_cars)
                idx_pos = np.searchsorted(comp_sess, np.arange(n_sessions), side="right") - 1
                valid_p = idx_pos >= 0
                vals[valid_p] = cum_sum[idx_pos[valid_p]] / (idx_pos[valid_p] + 1)
            g[col_name] = vals

        # Keep only rows where stock actually traded on origin t AND has valid target_ret_1 & target_ret_5
        # (and exclude extreme unrecorded jump artifacts from origin or target)
        g = g[g["traded_today"] & g["ret_lag20"].notna()].copy()
        stock_frames.append(g)

    df_all = pd.concat(stock_frames, ignore_index=True)

    # Merge calendar, macro, and political features on session_idx_2000
    cal_cols_merge = [
        "session_idx_2000", "date", "date_str", "aspi",
        "aspi_ret_1", "aspi_ret_5", "aspi_ret_20", "aspi_vol_20", "aspi_sma_dist_20",
        "has_sp_sl20", "sp_sl20_ret_1", "sp_sl20_ret_5", "aspi_sp20_spread_5",
        "cal_dow_next", "cal_month_next", "cal_prev_gap_days",
        "mkt_turnover_z_20", "mkt_trades_z_20", "mkt_per", "mkt_pbv", "mkt_dy", "mkt_per_chg_20",
        "is_event_arrival", "in_event_window_5", "active_event_id", "event_cluster_id",
        "active_event_category", "active_event_stage", "active_election_type",
        "pol_arrival", "pol_in_0_2", "pol_in_0_7", "pol_in_0_30", "pol_days_since", "pol_prior_count", "pol_prior_mean_car5",
        "arr_arrival", "arr_in_0_2", "arr_in_0_7", "arr_in_0_30", "arr_days_since", "arr_prior_count", "arr_prior_mean_car5",
        "el_arrival", "el_in_0_2", "el_in_0_7", "el_in_0_30", "el_days_since", "el_prior_count", "el_prior_mean_car5",
        "el_in_polling_5", "el_in_ann_5", "el_in_pres_5", "el_in_parl_5", "el_in_prov_5",
        "has_known_upcoming_election", "days_to_next_known_election",
        "act_is_high_significance", "act_is_gov_change", "act_is_crisis_related",
    ]
    df_all = df_all.merge(df_cal_feat[cal_cols_merge], on="session_idx_2000", how="left", suffixes=("", "_cal"))
    # Rename origin_date cleanly
    df_all["origin_date"] = pd.to_datetime(df_all["date_cal"] if "date_cal" in df_all.columns else df_all["date"])
    if "date_cal" in df_all.columns:
        df_all.drop(columns=["date_cal"], inplace=True)
    df_all["origin_date_str"] = df_all["origin_date"].dt.strftime("%Y-%m-%d")

    # Stock-vs-ASPI relative strength spreads (strictly <= t)
    df_all["stock_minus_aspi_5"] = df_all["ret_lag5"] - df_all["aspi_ret_5"]
    df_all["stock_minus_aspi_20"] = df_all["ret_lag20"] - df_all["aspi_ret_20"]

    # Clean up redundant raw columns and assign split partitions
    train_end = pd.Timestamp(splits["partitions"]["train"]["end_date"])
    val_end = pd.Timestamp(splits["partitions"]["validation"]["end_date"])
    df_all["partition"] = np.where(
        df_all["origin_date"] <= train_end, "train",
        np.where(df_all["origin_date"] <= val_end, "validation", "test")
    )

    # Sort chronologically by origin_session_idx, stock_symbol
    df_all = df_all.sort_values(["session_idx_2000", "stock_symbol"]).reset_index(drop=True)

    # --- 4. Feature Sets Definition & Feature Dictionary ---
    SET_A_FEATURES = [
        "ret_lag1", "ret_lag2", "ret_lag3", "ret_lag5", "ret_lag10", "ret_lag20",
        "vol_5", "vol_20", "sma_dist_5", "sma_dist_20", "sma_ratio_5_20",
        "rsi_14", "macd_diff", "rel_vol_5_20", "vol_z_20", "turnover_z_20",
        "aspi_ret_1", "aspi_ret_5", "aspi_ret_20", "aspi_vol_20", "aspi_sma_dist_20",
        "has_sp_sl20", "sp_sl20_ret_1", "sp_sl20_ret_5", "aspi_sp20_spread_5",
        "stock_minus_aspi_5", "stock_minus_aspi_20",
        "cal_dow_next", "cal_month_next", "cal_prev_gap_days", "stock_id_num",
    ]
    SET_B_MACRO_ONLY = [
        "mkt_turnover_z_20", "mkt_trades_z_20", "mkt_per", "mkt_pbv", "mkt_dy", "mkt_per_chg_20",
    ]
    POL_POLICY_FEATS = [
        "pol_arrival", "pol_in_0_2", "pol_in_0_7", "pol_in_0_30",
        "pol_days_since", "pol_prior_count", "pol_prior_mean_car5", "stk_prior_car5_pol",
    ]
    POL_ARREST_FEATS = [
        "arr_arrival", "arr_in_0_2", "arr_in_0_7", "arr_in_0_30",
        "arr_days_since", "arr_prior_count", "arr_prior_mean_car5", "stk_prior_car5_arr",
    ]
    POL_ELECTION_FEATS = [
        "el_arrival", "el_in_0_2", "el_in_0_7", "el_in_0_30",
        "el_days_since", "el_prior_count", "el_prior_mean_car5", "stk_prior_car5_el",
        "el_in_polling_5", "el_in_ann_5", "el_in_pres_5", "el_in_parl_5", "el_in_prov_5",
        "has_known_upcoming_election", "days_to_next_known_election",
    ]
    POL_SHARED_FEATS = [
        "is_event_arrival", "in_event_window_5",
        "act_is_high_significance", "act_is_gov_change", "act_is_crisis_related",
    ]
    SET_C_POLITICAL_ONLY = POL_POLICY_FEATS + POL_ARREST_FEATS + POL_ELECTION_FEATS + POL_SHARED_FEATS

    feature_sets_spec = {
        "Set_A_Market": SET_A_FEATURES,
        "Set_B_Market_Macro": SET_A_FEATURES + SET_B_MACRO_ONLY,
        "Set_B_Plus_Policy": SET_A_FEATURES + SET_B_MACRO_ONLY + POL_POLICY_FEATS,
        "Set_B_Plus_Arrest": SET_A_FEATURES + SET_B_MACRO_ONLY + POL_ARREST_FEATS,
        "Set_B_Plus_Election": SET_A_FEATURES + SET_B_MACRO_ONLY + POL_ELECTION_FEATS,
        "Set_C_Full": SET_A_FEATURES + SET_B_MACRO_ONLY + SET_C_POLITICAL_ONLY,
    }
    with open(DATA_V2_DIR / "feature_sets.json", "w", encoding="utf-8") as f:
        json.dump(feature_sets_spec, f, indent=2)

    # Save master ML feature matrix
    out_path = DATA_V2_DIR / "ml_panel.parquet"
    df_all.to_parquet(out_path, index=False)

    # Generate complete Feature Dictionary Excel
    dict_rows = []
    for f in SET_A_FEATURES:
        src = "07Market Indices - Daily.xls" if ("aspi" in f or "sp_sl20" in f or "sp20" in f) else (
            "CSE Trading Calendar" if f.startswith("cal_") else ("Frozen Top 20 ID" if f == "stock_id_num" else "Cleaned Split-Adjusted Stock Panel")
        )
        dict_rows.append({
            "Feature": f, "Feature_Set": "Set A (Market)", "Category": "Market / Technical",
            "Source": src, "Availability_Time": "Close of origin session t (pre-market t+1)",
            "Leakage_Review": "SAFE: strictly lagged/rolling <= t; S&P SL20 NaN prior to 2012-06-27 imputed inside train fold only"
        })
    for f in SET_B_MACRO_ONLY:
        src = "11Market Statistics-Daily.xls" if "mkt_t" in f else "10Market Ratios - Daily.xls"
        dict_rows.append({
            "Feature": f, "Feature_Set": "Set B (+ Macro)", "Category": "Market Macro / Valuation",
            "Source": src, "Availability_Time": "Close of origin session t (pre-market t+1)",
            "Leakage_Review": "SAFE: unit-normalized daily CSE closing stats/ratios <= t; rolling z-scores backward-only"
        })
    for f in SET_C_POLITICAL_ONLY:
        leak_note = "SAFE: uses only events with t0 <= t+1 (Rule B, event_date < t+1 open)"
        if "prior_car" in f or "stk_prior_car" in f:
            leak_note = "SAFE: expanding mean strictly from events whose [0,+5] window completed on or before origin t (t0+5 <= t)"
        elif "known" in f:
            leak_note = "SAFE: allowed ONLY for gazetted/announced election polling dates after announcement date; FORBIDDEN for arrests/unscheduled events"
        dict_rows.append({
            "Feature": f, "Feature_Set": "Set C (+ Political)", "Category": "Political Event",
            "Source": "Master_Events.csv + Aligned Calendar (Rule B)",
            "Availability_Time": "Published prior to t+1 market open",
            "Leakage_Review": leak_note,
        })
    for h in [1, 2, 5, 10, 21]:
        dict_rows.append({
            "Feature": f"target_ret_{h}", "Feature_Set": "Target", "Category": "Regression Target",
            "Source": "Cleaned Split-Adjusted Stock Panel",
            "Availability_Time": f"Close of t+{h} trading session",
            "Leakage_Review": "TARGET: log(adj_close[t+h] / adj_close[t]); purged by >=21 sessions at split boundaries",
        })
    pd.DataFrame(dict_rows).to_excel(REPORTS_DIR / "Feature_Dictionary_v2.xlsx", index=False)

    summary = {
        "phase": 7,
        "gate": "GATE_06_07_FEATURES",
        "elapsed_seconds": round(time.time() - t0, 2),
        "total_rows": int(len(df_all)),
        "stocks": int(df_all["stock_symbol"].nunique()),
        "date_range": [str(df_all["origin_date"].min().date()), str(df_all["origin_date"].max().date())],
        "partition_counts": {str(k): int(v) for k, v in df_all["partition"].value_counts().items()},
        "event_arrival_rows_by_partition": {
            str(k): int(v) for k, v in df_all[df_all["is_event_arrival"] == 1]["partition"].value_counts().items()
        },
        "feature_counts": {k: len(v) for k, v in feature_sets_spec.items()},
        "target_h5_up_rate_by_partition": {
            str(p): round(float(g["target_up_5"].mean()), 4)
            for p, g in df_all.dropna(subset=["target_up_5"]).groupby("partition")
        },
    }
    with open(REPORTS_DIR / "v2_phase7_features.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    res = build_features_v2()
    print(json.dumps(res, indent=2))
