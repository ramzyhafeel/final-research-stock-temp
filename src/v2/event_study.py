"""Phase 4: Rigorous Market Model Event Study (RQ1-RQ4) with BMP, Corrado Rank, Cluster, and 10,000-draw Placebo Tests."""

from __future__ import annotations
import json
import time
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
from scipy import stats

from src.v2.config_loader import DATA_V2_DIR, REPORTS_DIR, SEED


WINDOWS: List[Tuple[str, int, int]] = [
    ("[-1,+1]", -1, 1),
    ("[0,+1]", 0, 1),
    ("[0,+5]", 0, 5),
    ("[0,+7]", 0, 7),
    ("[0,+21]", 0, 21),
    ("[-5,+5]", -5, 5),
]


def _bh_fdr(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR adjusted p-values."""
    n = len(pvals)
    if n == 0:
        return pvals
    p = np.asarray(pvals, dtype=float)
    valid = np.isfinite(p)
    out = np.full(n, np.nan)
    if not valid.any():
        return out
    pv = p[valid]
    m = len(pv)
    order = np.argsort(pv)
    ranked = pv[order]
    adj = np.empty(m)
    prev = 1.0
    for i in range(m - 1, -1, -1):
        val = min(prev, ranked[i] * m / (i + 1))
        adj[i] = val
        prev = val
    res = np.empty(m)
    res[order] = np.clip(adj, 0.0, 1.0)
    out[valid] = res
    return out


def run_event_study_v2() -> Dict[str, Any]:
    t0 = time.time()
    rng = np.random.default_rng(SEED)

    df_cal = pd.read_parquet(DATA_V2_DIR / "trading_calendar.parquet").sort_values("session_idx_2000").reset_index(drop=True)
    df_ev = pd.read_parquet(DATA_V2_DIR / "aligned_events.parquet").sort_values("t0_session_idx").reset_index(drop=True)
    df_stk = pd.read_parquet(DATA_V2_DIR / "cleaned_stock_data.parquet")

    n_sessions = len(df_cal)
    aspi_px = df_cal["aspi"].values
    aspi_ret = df_cal["aspi_log_return"].values

    # Build dense [session x symbol] matrices for split-adjusted close & consecutive log return
    # Exclude extreme >3x unrecorded jumps from estimation OLS returns
    df_stk_clean = df_stk.copy()
    df_stk_clean["clean_log_ret"] = np.where(
        df_stk_clean["is_consecutive_session"] & (~df_stk_clean["is_extreme_jump"].fillna(False)),
        df_stk_clean["log_return"],
        np.nan,
    )

    px_mat = df_stk_clean.pivot(index="session_idx_2000", columns="stock_symbol", values="adj_close").reindex(range(n_sessions))
    ret_mat = df_stk_clean.pivot(index="session_idx_2000", columns="stock_symbol", values="clean_log_ret").reindex(range(n_sessions))
    vol_mat = df_stk_clean.pivot(index="session_idx_2000", columns="stock_symbol", values="trading_volume").reindex(range(n_sessions))

    symbols = list(px_mat.columns)
    sym_meta = (
        df_stk_clean.sort_values("date")
        .groupby("stock_symbol")
        .agg(company_code=("company_code", "first"), company_name=("company_name", "last"), sector=("sector", "first"))
        .to_dict(orient="index")
    )

    px_arr = px_mat.to_numpy(dtype=float)          # [T, S]
    ret_arr = ret_mat.to_numpy(dtype=float)        # [T, S]
    vol_arr = vol_mat.to_numpy(dtype=float)        # [T, S]

    # Precompute daily market-model residuals on every session via [-120, -21] estimation window
    # For fast placebo & curve calculation, pre-extract market window statistics
    print("Computing event-study Market Model impacts across 142 events and 397 symbols...")
    impact_rows: List[Dict[str, Any]] = []

    # Also build daily AR matrix for events [-30, +30] for CAAR curves
    taus = np.arange(-30, 31)
    event_curve_store: Dict[int, np.ndarray] = {}  # event_idx -> [len(taus)] cross-sectional mean AR

    # Helper to estimate market model on [t0-120 : t0-20] for all symbols at a given t0_idx
    def compute_session_ar_and_cars(t0_idx: int, min_est_obs: int = 40):
        if t0_idx < 125 or t0_idx + 22 >= n_sessions:
            return None
        est_slice = slice(t0_idx - 120, t0_idx - 20)  # 100 sessions: [-120, -21]
        rm_est = aspi_ret[est_slice]                   # [100]
        ri_est = ret_arr[est_slice, :]                 # [100, S]

        valid_mask = np.isfinite(ri_est) & np.isfinite(rm_est)[:, None]
        n_obs = valid_mask.sum(axis=0)
        # Filter stocks with >= min_est_obs in estimation window AND valid baseline price at t0-1
        base_px = px_arr[t0_idx - 1, :]
        t0_px = px_arr[t0_idx, :]
        eligible = (n_obs >= min_est_obs) & np.isfinite(base_px) & (base_px > 0) & np.isfinite(t0_px) & (t0_px > 0)
        if not eligible.any():
            return None

        idx_el = np.where(eligible)[0]
        R = ri_est[:, idx_el]
        M = np.where(valid_mask[:, idx_el], rm_est[:, None], np.nan)
        R_clean = np.where(valid_mask[:, idx_el], R, np.nan)

        m_mean = np.nanmean(M, axis=0)
        r_mean = np.nanmean(R_clean, axis=0)
        dm = M - m_mean
        dr = R_clean - r_mean
        sxx = np.nansum(dm * dm, axis=0)
        sxy = np.nansum(dm * dr, axis=0)
        beta = np.where(sxx > 1e-12, sxy / sxx, 1.0)
        alpha = r_mean - beta * m_mean

        resid = R_clean - (alpha[None, :] + beta[None, :] * M)
        # Estimation residual std (ddof=2)
        n_e = n_obs[idx_el]
        rss = np.nansum(resid * resid, axis=0)
        sigma = np.sqrt(np.maximum(rss / np.maximum(n_e - 2, 1), 1e-10))
        return idx_el, alpha, beta, sigma, n_e, m_mean, sxx, resid

    # Store per-event curve matrix for CAAR curves
    ev_daily_ar_means: List[Dict[str, Any]] = []

    for rule_name, idx_col in [("Rule_B_Conservative", "t0_session_idx"), ("Rule_A_Sensitivity", "rule_a_t0_session_idx")]:
        is_primary = (rule_name == "Rule_B_Conservative")
        for ev_pos, ev in df_ev.iterrows():
            t0_idx = int(ev[idx_col])
            res = compute_session_ar_and_cars(t0_idx)
            if res is None:
                continue
            idx_el, alpha, beta, sigma, n_e, m_mean, sxx, est_resid = res

            # Daily AR over [-30, +30] for primary rule
            if is_primary:
                tau_indices = np.clip(t0_idx + taus, 0, n_sessions - 1)
                valid_tau = (t0_idx + taus >= 0) & (t0_idx + taus < n_sessions)
                ri_win = ret_arr[tau_indices][:, idx_el]          # [61, K]
                rm_win = aspi_ret[tau_indices][:, None]           # [61, 1]
                ar_win = ri_win - (alpha[None, :] + beta[None, :] * rm_win)
                ar_win[~valid_tau, :] = np.nan
                # Cross-sectional mean AR across eligible stocks on this event
                cs_mean_ar = np.nanmean(ar_win, axis=1)
                event_curve_store[int(ev_pos)] = cs_mean_ar

            # Compute CARs & SCARs & Corrado rank stats for each window
            win_data: Dict[str, Dict[str, np.ndarray]] = {}
            for wname, a, b in WINDOWS:
                L = b - a + 1
                p_start = px_arr[t0_idx + a - 1, idx_el]
                p_end = px_arr[t0_idx + b, idx_el]
                valid_w = np.isfinite(p_start) & (p_start > 0) & np.isfinite(p_end) & (p_end > 0)

                cum_ri = np.where(valid_w, np.log(p_end / p_start), np.nan)
                cum_rm = np.log(aspi_px[t0_idx + b] / aspi_px[t0_idx + a - 1])
                exp_mm = L * alpha + beta * cum_rm
                car_mm = cum_ri - exp_mm
                # Constant-mean benchmark CAR
                r_bar = np.nanmean(np.where(np.isfinite(est_resid), est_resid + alpha[None, :] + beta[None, :] * aspi_ret[t0_idx - 120:t0_idx - 20][:, None], np.nan), axis=0)
                car_cm = cum_ri - (L * r_bar)

                # BMP forecast-adjusted standard error
                rm_sum_dev = cum_rm - L * m_mean
                var_fac = L + (L ** 2) / np.maximum(n_e, 1) + (rm_sum_dev ** 2) / np.maximum(sxx, 1e-12)
                s_car = sigma * np.sqrt(np.maximum(var_fac, 1e-10))
                scar = car_mm / s_car

                # Corrado rank statistic for [a, b] using daily AR ranks in [-120..-21] U [a..b]
                ar_ev_win = ret_arr[t0_idx + a:t0_idx + b + 1][:, idx_el] - (
                    alpha[None, :] + beta[None, :] * aspi_ret[t0_idx + a:t0_idx + b + 1][:, None]
                )
                # Combined series [100 + L, K]
                comb = np.vstack([est_resid, ar_ev_win])
                # Compute normalized rank u_{i,t} = (rank - 0.5*(M_i+1)) / sqrt(var) per stock
                corrado_t = np.full(len(idx_el), np.nan)
                for j in range(len(idx_el)):
                    col = comb[:, j]
                    est_v = np.isfinite(col[:100])
                    ev_v = np.isfinite(col[100:])
                    if est_v.sum() >= 30 and ev_v.any():
                        valid_all = np.isfinite(col)
                        ranks = np.full_like(col, np.nan)
                        ranks[valid_all] = stats.rankdata(col[valid_all])
                        M_tot = valid_all.sum()
                        u = (ranks - 0.5 * (M_tot + 1.0))
                        s_u = np.sqrt(np.nanmean(u[:100] ** 2))
                        if s_u > 1e-12:
                            # Event window average standardized rank scaled by sqrt(n_ev_valid)
                            ev_u = u[100:][ev_v]
                            corrado_t[j] = np.sum(ev_u) / (np.sqrt(len(ev_u)) * s_u)

                win_data[wname] = {
                    "cum_ri": cum_ri,
                    "cum_rm": np.full(len(idx_el), cum_rm),
                    "car_mm": car_mm,
                    "car_cm": car_cm,
                    "scar": scar,
                    "corrado": corrado_t,
                }

            if is_primary:
                # Only save full stock-event panel for primary Rule B
                px_m1 = px_arr[t0_idx - 1, idx_el]
                px_0 = px_arr[t0_idx, idx_el]
                px_p1 = px_arr[t0_idx + 1, idx_el]
                px_p5 = px_arr[t0_idx + 5, idx_el]
                px_p21 = px_arr[t0_idx + 21, idx_el]
                est_vol = np.nanmean(vol_arr[t0_idx - 120:t0_idx - 20][:, idx_el], axis=0)
                est_to_days = np.isfinite(vol_arr[t0_idx - 120:t0_idx - 20][:, idx_el]).sum(axis=0)

                for j, s_col_idx in enumerate(idx_el):
                    sym = symbols[s_col_idx]
                    meta = sym_meta[sym]
                    rec = {
                        "event_id": ev["event_id"],
                        "event_cluster_id": ev["event_cluster_id"],
                        "event_date": ev["event_date"],
                        "event_date_str": ev["event_date_str"],
                        "t0_date": ev["t0_date"],
                        "t0_date_str": ev["t0_date_str"],
                        "t0_session_idx": t0_idx,
                        "event_category": ev["event_category"],
                        "election_type": ev["election_type"],
                        "event_stage": ev["event_stage"],
                        "event_title": ev["event_title"],
                        "stock_symbol": sym,
                        "company_code": meta["company_code"],
                        "company_name": meta["company_name"],
                        "sector": meta["sector"],
                        "alpha": float(alpha[j]),
                        "beta": float(beta[j]),
                        "sigma_est": float(sigma[j]),
                        "n_est_obs": int(n_e[j]),
                        "est_avg_volume": float(est_vol[j]) if np.isfinite(est_vol[j]) else 0.0,
                        "est_traded_days": int(est_to_days[j]),
                        "adj_close_t_minus_1": float(px_m1[j]),
                        "adj_close_t0": float(px_0[j]),
                        "adj_close_t_plus_1": float(px_p1[j]) if np.isfinite(px_p1[j]) else np.nan,
                        "adj_close_t_plus_5": float(px_p5[j]) if np.isfinite(px_p5[j]) else np.nan,
                        "adj_close_t_plus_21": float(px_p21[j]) if np.isfinite(px_p21[j]) else np.nan,
                    }
                    for wname, _, _ in WINDOWS:
                        w_tag = wname.replace("[", "").replace("]", "").replace(",", "_").replace("+", "p").replace("-", "m")
                        rec[f"ret_{w_tag}"] = float(win_data[wname]["cum_ri"][j]) if np.isfinite(win_data[wname]["cum_ri"][j]) else np.nan
                        rec[f"mkt_{w_tag}"] = float(win_data[wname]["cum_rm"][j]) if np.isfinite(win_data[wname]["cum_rm"][j]) else np.nan
                        rec[f"car_mm_{w_tag}"] = float(win_data[wname]["car_mm"][j]) if np.isfinite(win_data[wname]["car_mm"][j]) else np.nan
                        rec[f"car_cm_{w_tag}"] = float(win_data[wname]["car_cm"][j]) if np.isfinite(win_data[wname]["car_cm"][j]) else np.nan
                        rec[f"scar_{w_tag}"] = float(win_data[wname]["scar"][j]) if np.isfinite(win_data[wname]["scar"][j]) else np.nan
                        rec[f"corrado_{w_tag}"] = float(win_data[wname]["corrado"][j]) if np.isfinite(win_data[wname]["corrado"][j]) else np.nan
                    impact_rows.append(rec)
            else:
                # Rule A summary records (just event-level mean CARs for sensitivity comparison)
                for wname, _, _ in WINDOWS:
                    ev_daily_ar_means.append({
                        "event_id": ev["event_id"],
                        "event_category": ev["event_category"],
                        "election_type": ev["election_type"],
                        "window": wname,
                        "rule_a_mean_car": float(np.nanmean(win_data[wname]["car_mm"])),
                    })

    df_impact = pd.DataFrame(impact_rows)
    df_rule_a = pd.DataFrame(ev_daily_ar_means)

    # --- Precompute Non-Event Market Model CARs for 10,000-draw Placebo Permutation ---
    print("Computing non-event baseline distribution for 10,000-draw placebo permutation...")
    # Vectorized rolling [-120, -21] OLS parameters across entire calendar
    df_ret = pd.DataFrame(ret_arr)
    df_rm = pd.Series(aspi_ret)
    # Shift by 21 so window ends at t-21
    rm_s = df_rm.shift(21)
    ri_s = df_ret.shift(21)
    # Rolling 100-session cov/var/mean (min_periods=40)
    var_rm = rm_s.rolling(100, min_periods=40).var()
    mean_rm = rm_s.rolling(100, min_periods=40).mean()
    cov_ri_rm = ri_s.rolling(100, min_periods=40).cov(rm_s)
    mean_ri = ri_s.rolling(100, min_periods=40).mean()
    beta_all = cov_ri_rm.div(var_rm, axis=0).to_numpy(dtype=float)
    alpha_all = (mean_ri - beta_all * mean_rm.to_numpy()[:, None]).to_numpy(dtype=float)

    # Identify eligible non-event trading days: outside [-10, +10] of all real t0_session_idx, and 125 <= t < T-31
    real_t0s = df_ev["t0_session_idx"].unique()
    is_near_event = np.zeros(n_sessions, dtype=bool)
    for rt in real_t0s:
        is_near_event[max(0, rt - 10):min(n_sessions, rt + 11)] = True
    non_event_idx = np.where((~is_near_event) & (np.arange(n_sessions) >= 125) & (np.arange(n_sessions) < n_sessions - 31))[0]

    # Compute cross-sectional mean daily AR on [-30, +30] and window CARs for every non-event date
    # Daily AR on session t using t's own [-120, -21] model: AR_{i,t} = R_{i,t} - (alpha_{i,t} + beta_{i,t} * R_{m,t})
    # For placebo event at non_event day t, we use fixed (alpha_{i,t}, beta_{i,t}) over [t-30..t+30]
    placebo_window_means: Dict[str, np.ndarray] = {wname: np.full(len(non_event_idx), np.nan) for wname, _, _ in WINDOWS}
    placebo_curve_mat = np.full((len(non_event_idx), len(taus)), np.nan)

    for p_i, t_idx in enumerate(non_event_idx):
        a_vec = alpha_all[t_idx, :]
        b_vec = beta_all[t_idx, :]
        elig = np.isfinite(a_vec) & np.isfinite(b_vec) & np.isfinite(px_arr[t_idx - 1, :]) & np.isfinite(px_arr[t_idx, :])
        if elig.sum() < 15:
            continue
        ri_w = ret_arr[t_idx - 30:t_idx + 31][:, elig]
        rm_w = aspi_ret[t_idx - 30:t_idx + 31][:, None]
        ar_w = ri_w - (a_vec[elig][None, :] + b_vec[elig][None, :] * rm_w)
        placebo_curve_mat[p_i, :] = np.nanmean(ar_w, axis=1)
        for wname, a, b in WINDOWS:
            L = b - a + 1
            ps = px_arr[t_idx + a - 1, elig]
            pe = px_arr[t_idx + b, elig]
            vw = np.isfinite(ps) & (ps > 0) & np.isfinite(pe) & (pe > 0)
            if vw.sum() < 10:
                continue
            cri = np.log(pe[vw] / ps[vw])
            crm = np.log(aspi_px[t_idx + b] / aspi_px[t_idx + a - 1])
            c_mm = cri - (L * a_vec[elig][vw] + b_vec[elig][vw] * crm)
            placebo_window_means[wname][p_i] = float(np.nanmean(c_mm))

    # --- Statistical Testing Table across Slices x Windows ---
    slices: List[Tuple[str, str, pd.Series]] = [
        ("ALL", "All Political Events", pd.Series(True, index=df_impact.index)),
        ("CATEGORY", "GOVERNMENT_POLICY", df_impact["event_category"] == "GOVERNMENT_POLICY"),
        ("CATEGORY", "POLITICAL_ARREST", df_impact["event_category"] == "POLITICAL_ARREST"),
        ("CATEGORY", "ELECTION", df_impact["event_category"] == "ELECTION"),
    ]
    for et in ["Presidential", "Parliamentary", "Provincial", "Local"]:
        slices.append(("ELECTION_TYPE", et, (df_impact["event_category"] == "ELECTION") & (df_impact["election_type"] == et)))
    for stg in ["Polling_Result", "Announcement_Dissolution", "Crisis_Ruling", "Postponement"]:
        slices.append(("ELECTION_STAGE", stg, (df_impact["event_category"] == "ELECTION") & (df_impact["event_stage"] == stg)))

    N_DRAWS = 10000
    test_rows: List[Dict[str, Any]] = []

    for slice_group, slice_name, mask in slices:
        sub = df_impact[mask]
        if sub.empty:
            continue
        n_events = int(sub["event_id"].nunique())
        n_clusters = int(sub["event_cluster_id"].nunique())

        for wname, a, b in WINDOWS:
            w_tag = wname.replace("[", "").replace("]", "").replace(",", "_").replace("+", "p").replace("-", "m")
            cars = sub[f"car_mm_{w_tag}"].dropna().to_numpy(dtype=float)
            cars_cm = sub[f"car_cm_{w_tag}"].dropna().to_numpy(dtype=float)
            scars = sub[f"scar_{w_tag}"].dropna().to_numpy(dtype=float)
            corrs = sub[f"corrado_{w_tag}"].dropna().to_numpy(dtype=float)
            n_obs = len(cars)
            if n_obs < 5:
                continue

            caar = float(np.mean(cars))
            caar_cm = float(np.mean(cars_cm)) if len(cars_cm) > 0 else np.nan
            se_cs = float(np.std(cars, ddof=1) / np.sqrt(n_obs))
            t_cs = caar / se_cs if se_cs > 1e-12 else 0.0
            p_cs = float(2.0 * stats.t.sf(abs(t_cs), df=n_obs - 1))

            # BMP Standardized Cross-Sectional Test
            t_bmp = float(np.mean(scars) * np.sqrt(len(scars)) / np.std(scars, ddof=1)) if len(scars) > 1 and np.std(scars, ddof=1) > 1e-12 else 0.0
            p_bmp = float(2.0 * stats.t.sf(abs(t_bmp), df=max(len(scars) - 1, 1)))

            # Corrado Rank Test
            z_corr = float(np.mean(corrs) * np.sqrt(len(corrs))) if len(corrs) > 0 else 0.0
            p_corr = float(2.0 * stats.norm.sf(abs(z_corr)))

            # Event-Cluster Portfolio Test (robust to cross-sectional correlation on same date)
            clu_means = sub.groupby("event_cluster_id")[f"car_mm_{w_tag}"].mean().dropna().to_numpy(dtype=float)
            if len(clu_means) >= 3:
                t_clu, p_clu = stats.ttest_1samp(clu_means, 0.0)
                t_clu, p_clu = float(t_clu), float(p_clu)
            else:
                t_clu, p_clu = np.nan, np.nan

            # Placebo Permutation Test (10,000 draws of n_events non-event dates)
            pool = placebo_window_means[wname]
            pool = pool[np.isfinite(pool)]
            draw_idx = rng.integers(0, len(pool), size=(N_DRAWS, max(n_events, 1)))
            placebo_means = pool[draw_idx].mean(axis=1)
            # Compare event-level mean CAR (or observation CAAR) vs placebo event-level mean distribution
            obs_ev_mean = float(sub.groupby("event_id")[f"car_mm_{w_tag}"].mean().mean())
            p_placebo = float((np.abs(placebo_means) >= abs(obs_ev_mean)).mean())
            plac_lo, plac_hi = float(np.percentile(placebo_means, 2.5)), float(np.percentile(placebo_means, 97.5))

            # Rule A sensitivity comparison
            if slice_group == "ALL":
                ra_sub = df_rule_a[df_rule_a["window"] == wname]["rule_a_mean_car"]
            elif slice_group == "CATEGORY":
                ra_sub = df_rule_a[(df_rule_a["window"] == wname) & (df_rule_a["event_category"] == slice_name)]["rule_a_mean_car"]
            elif slice_group == "ELECTION_TYPE":
                ra_sub = df_rule_a[(df_rule_a["window"] == wname) & (df_rule_a["election_type"] == slice_name)]["rule_a_mean_car"]
            else:
                ra_sub = pd.Series(dtype=float)
            rule_a_caar = float(ra_sub.mean()) if len(ra_sub) > 0 else np.nan

            test_rows.append({
                "slice_group": slice_group,
                "slice_name": slice_name,
                "window": wname,
                "n_obs": n_obs,
                "n_events": n_events,
                "n_clusters": n_clusters,
                "caar_pct": round(caar * 100.0, 4),
                "event_mean_car_pct": round(obs_ev_mean * 100.0, 4),
                "const_mean_caar_pct": round(caar_cm * 100.0, 4) if np.isfinite(caar_cm) else np.nan,
                "rule_a_ev_car_pct": round(rule_a_caar * 100.0, 4) if np.isfinite(rule_a_caar) else np.nan,
                "t_cs": round(t_cs, 3),
                "p_cs": round(p_cs, 5),
                "t_bmp": round(t_bmp, 3),
                "p_bmp": round(p_bmp, 5),
                "z_corrado": round(z_corr, 3),
                "p_corrado": round(p_corr, 5),
                "t_cluster": round(t_clu, 3) if np.isfinite(t_clu) else np.nan,
                "p_cluster": round(p_clu, 5) if np.isfinite(p_clu) else np.nan,
                "p_placebo_10k": round(p_placebo, 5),
                "placebo_ci95_lo_pct": round(plac_lo * 100.0, 4),
                "placebo_ci95_hi_pct": round(plac_hi * 100.0, 4),
            })

    df_tests = pd.DataFrame(test_rows)
    # Apply BH-FDR across all tests on p_bmp, p_corrado, p_cluster, p_placebo_10k
    df_tests["p_bmp_fdr"] = np.round(_bh_fdr(df_tests["p_bmp"].values), 5)
    df_tests["p_corrado_fdr"] = np.round(_bh_fdr(df_tests["p_corrado"].values), 5)
    df_tests["p_cluster_fdr"] = np.round(_bh_fdr(df_tests["p_cluster"].values), 5)
    df_tests["p_placebo_fdr"] = np.round(_bh_fdr(df_tests["p_placebo_10k"].values), 5)
    df_tests["sig_cluster_fdr_05"] = df_tests["p_cluster_fdr"] < 0.05
    df_tests["sig_bmp_fdr_05"] = df_tests["p_bmp_fdr"] < 0.05

    # --- Build CAAR Curves [-30, +30] with 10,000-draw Placebo Bands ---
    curve_slices = [
        ("ALL", "All Political Events", df_ev.index.tolist()),
        ("CATEGORY", "GOVERNMENT_POLICY", df_ev.index[df_ev["event_category"] == "GOVERNMENT_POLICY"].tolist()),
        ("CATEGORY", "POLITICAL_ARREST", df_ev.index[df_ev["event_category"] == "POLITICAL_ARREST"].tolist()),
        ("CATEGORY", "ELECTION", df_ev.index[df_ev["event_category"] == "ELECTION"].tolist()),
        ("ELECTION_TYPE", "Presidential", df_ev.index[(df_ev["event_category"] == "ELECTION") & (df_ev["election_type"] == "Presidential")].tolist()),
        ("ELECTION_TYPE", "Parliamentary", df_ev.index[(df_ev["event_category"] == "ELECTION") & (df_ev["election_type"] == "Parliamentary")].tolist()),
        ("ELECTION_TYPE", "Provincial", df_ev.index[(df_ev["event_category"] == "ELECTION") & (df_ev["election_type"] == "Provincial")].tolist()),
        ("ELECTION_TYPE", "Local", df_ev.index[(df_ev["event_category"] == "ELECTION") & (df_ev["election_type"] == "Local")].tolist()),
    ]
    valid_plac_rows = np.isfinite(placebo_curve_mat).all(axis=1)
    plac_curves_valid = placebo_curve_mat[valid_plac_rows]

    curve_rows: List[Dict[str, Any]] = []
    for sgrp, sname, ev_indices in curve_slices:
        mat = np.array([event_curve_store[i] for i in ev_indices if i in event_curve_store])
        if len(mat) == 0:
            continue
        k_ev = len(mat)
        # Cumulative AR starting from tau=-10 or tau=-30; provide both daily AR and CAAR anchored at tau=-1 (t0=0 starts accumulating)
        # Anchor CAAR at tau = -1 (so CAAR(-1)=0; CAAR(t) = sum_{0..t} AR for t>=0, and -sum_{t+1..-1} AR for t<-1)
        mean_ar = np.nanmean(mat, axis=0)          # [61]
        # Cumulative from -30 AND cumulative anchored at 0 (from t=0)
        caar_from_m30 = np.cumsum(mean_ar)
        idx_m1 = int(np.where(taus == -1)[0][0])
        caar_anchored_0 = caar_from_m30 - caar_from_m30[idx_m1]

        # Placebo 10,000 draws of k_ev curves anchored at tau=-1
        d_idx = rng.integers(0, len(plac_curves_valid), size=(N_DRAWS, k_ev))
        plac_mean_ar = plac_curves_valid[d_idx].mean(axis=1)   # [10000, 61]
        plac_caar = np.cumsum(plac_mean_ar, axis=1)
        plac_caar_anch = plac_caar - plac_caar[:, [idx_m1]]
        ci_lo = np.percentile(plac_caar_anch, 2.5, axis=0)
        ci_hi = np.percentile(plac_caar_anch, 97.5, axis=0)

        for t_i, tau in enumerate(taus):
            curve_rows.append({
                "slice_group": sgrp,
                "slice_name": sname,
                "tau": int(tau),
                "n_events": int(k_ev),
                "mean_ar_pct": round(float(mean_ar[t_i] * 100.0), 4),
                "caar_pct": round(float(caar_anchored_0[t_i] * 100.0), 4),
                "placebo_ci95_lo_pct": round(float(ci_lo[t_i] * 100.0), 4),
                "placebo_ci95_hi_pct": round(float(ci_hi[t_i] * 100.0), 4),
                "outside_placebo_band": bool(caar_anchored_0[t_i] < ci_lo[t_i] or caar_anchored_0[t_i] > ci_hi[t_i]),
            })

    df_curves = pd.DataFrame(curve_rows)

    # Save outputs
    df_impact.to_parquet(DATA_V2_DIR / "event_study_stock_impacts.parquet", index=False)
    df_tests.to_parquet(DATA_V2_DIR / "event_study_summary_tests.parquet", index=False)
    df_curves.to_parquet(DATA_V2_DIR / "event_study_caar_curves.parquet", index=False)

    with pd.ExcelWriter(REPORTS_DIR / "Event_Study_Results_v2.xlsx", engine="openpyxl") as writer:
        df_tests.to_excel(writer, sheet_name="Hypothesis_Tests", index=False)
        df_curves.to_excel(writer, sheet_name="CAAR_Curves", index=False)
        df_impact.head(10000).to_excel(writer, sheet_name="Stock_Event_Impacts_Sample", index=False)

    summary = {
        "phase": 4,
        "gate": "GATE_04_EVENT_STUDY",
        "elapsed_seconds": round(time.time() - t0, 2),
        "usable_stock_event_obs": int(len(df_impact)),
        "events_evaluated": int(df_impact["event_id"].nunique()),
        "clusters_evaluated": int(df_impact["event_cluster_id"].nunique()),
        "stocks_evaluated": int(df_impact["stock_symbol"].nunique()),
        "placebo_draws": N_DRAWS,
        "non_event_dates_pool": int(len(plac_curves_valid)),
        "headline_0_5_results": df_tests[df_tests["window"] == "[0,+5]"][
            ["slice_group", "slice_name", "n_obs", "n_events", "caar_pct", "p_bmp_fdr", "p_cluster_fdr", "p_placebo_fdr"]
        ].to_dict(orient="records"),
    }
    with open(REPORTS_DIR / "v2_phase4_event_study.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Phase 4 Event Study complete in {summary['elapsed_seconds']}s: {len(df_impact):,} stock-event obs across {df_impact['event_id'].nunique()} events.")
    return summary


if __name__ == "__main__":
    res = run_event_study_v2()
    print(json.dumps(res, indent=2))
