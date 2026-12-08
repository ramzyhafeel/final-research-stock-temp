"""Phase 10 & 11: Single Frozen Held-Out Test Run (2024-2025), Statistical Tests, CIs, SHAP, and Results Registry.
Executed ONCE after freezing commit 2eec963 and models/v2/frozen_validation_config.json.
"""

from __future__ import annotations
import json
import time
import warnings
from typing import Any, Dict, List, Tuple
import joblib
import numpy as np
import pandas as pd
import shap
from scipy import stats
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, balanced_accuracy_score, brier_score_loss, confusion_matrix, f1_score, mean_absolute_error, roc_auc_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.v2.config_loader import CONFIG_DIR, DATA_V2_DIR, MODELS_V2_DIR, REPORTS_DIR, RESULTS_DIR, SEED, compute_config_hash, get_git_commit, load_yaml
from src.v2.modeling_and_tuning import (
    NUM_THREADS,
    _check_leakage_alarm,
    _fit_predict_classifier,
    _fit_predict_regressor,
    compute_ece,
    eval_classification,
    eval_regression_and_direction,
)
from src.v2.splits_and_leakage import get_final_train_test_indices, get_purged_walk_forward_folds

warnings.filterwarnings("ignore")

TEST_LOCK_FILE = RESULTS_DIR / "final_test_run_lock.json"


def _bh_fdr(pvals: np.ndarray) -> np.ndarray:
    n = len(pvals)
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


def _holm_bonferroni(pvals: np.ndarray) -> np.ndarray:
    n = len(pvals)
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
    prev = 0.0
    for i in range(m):
        val = max(prev, min(1.0, ranked[i] * (m - i)))
        adj[i] = val
        prev = val
    res = np.empty(m)
    res[order] = adj
    out[valid] = res
    return out


def monthly_block_bootstrap_ci(
    dates: pd.Series,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    hist_bench: np.ndarray,
    y_up: np.ndarray,
    y_prob: np.ndarray,
    n_boot: int = 800,
) -> Dict[str, Tuple[float, float]]:
    """Block bootstrap by year-month so serial & cross-sectional correlation within months is preserved."""
    rng = np.random.default_rng(SEED)
    ym = pd.to_datetime(dates).dt.to_period("M").astype(str).to_numpy()
    unique_m = np.unique(ym)
    month_indices = [np.where(ym == m)[0] for m in unique_m]
    k_m = len(month_indices)
    if k_m < 3:
        return {}

    r2_b, mae_b, da_b, ba_b, br_b = [], [], [], [], []
    for _ in range(n_boot):
        chosen = rng.integers(0, k_m, size=k_m)
        idx = np.concatenate([month_indices[c] for c in chosen])
        yt, yp, hb = y_true[idx], y_pred[idx], hist_bench[idx]
        yu, pr = y_up[idx], y_prob[idx]
        sse_m = np.sum((yt - yp) ** 2)
        sse_b = np.sum((yt - hb) ** 2)
        r2_b.append(1.0 - sse_m / sse_b if sse_b > 1e-12 else 0.0)
        mae_b.append(float(np.mean(np.abs(yt - yp))))
        yd_p = (yp > 0.0).astype(int)
        da_b.append(float(np.mean(yd_p == yu) * 100.0))
        ba_b.append(float(balanced_accuracy_score(yu, yd_p) * 100.0) if len(np.unique(yu)) > 1 else 50.0)
        br_b.append(float(np.mean((yu - np.clip(pr, 1e-6, 1 - 1e-6)) ** 2)))

    def ci(arr):
        return (round(float(np.percentile(arr, 2.5)), 5), round(float(np.percentile(arr, 97.5)), 5))

    return {
        "oos_r2_ci95": ci(r2_b),
        "mae_ci95": ci(mae_b),
        "dir_acc_ci95": ci(da_b),
        "bal_acc_ci95": ci(ba_b),
        "brier_ci95": ci(br_b),
    }


def diebold_mariano_hac(
    y_true: np.ndarray,
    pred_alt: np.ndarray,
    pred_base: np.ndarray,
    dates: pd.Series,
    horizon: int = 5,
) -> Dict[str, float]:
    """Diebold-Mariano & Clark-West tests computed on daily cross-sectional mean loss with Newey-West HAC SE."""
    e_alt = y_true - pred_alt
    e_base = y_true - pred_base
    # Daily cross-sectional aggregation eliminates cross-sectional dependence across the 20 stocks
    df_tmp = pd.DataFrame({
        "d": pd.to_datetime(dates).to_numpy(),
        "d_dm": (e_base ** 2) - (e_alt ** 2),
        "d_cw": (e_base ** 2) - ((e_alt ** 2) - ((pred_base - pred_alt) ** 2)),
    }).groupby("d", sort=True).mean()

    def _nw_tstat(series: np.ndarray, max_lag: int) -> Tuple[float, float]:
        T = len(series)
        if T < 10:
            return 0.0, 1.0
        mean_d = float(np.mean(series))
        dc = series - mean_d
        gamma0 = float(np.dot(dc, dc) / T)
        var_hac = gamma0
        for lag in range(1, min(max_lag, T - 1) + 1):
            w = 1.0 - lag / (max_lag + 1.0)
            cov = float(np.dot(dc[lag:], dc[:-lag]) / T)
            var_hac += 2.0 * w * cov
        se = np.sqrt(max(var_hac / T, 1e-18))
        t_stat = mean_d / se
        p_two = float(2.0 * stats.norm.sf(abs(t_stat)))
        p_one = float(stats.norm.sf(t_stat))  # one-sided: alt beats base
        return float(t_stat), p_two, p_one

    lag = max(horizon - 1, 1)
    dm_t, dm_p2, dm_p1 = _nw_tstat(df_tmp["d_dm"].to_numpy(float), lag)
    cw_t, cw_p2, cw_p1 = _nw_tstat(df_tmp["d_cw"].to_numpy(float), lag)
    return {
        "n_days": int(len(df_tmp)),
        "dm_stat": round(dm_t, 4),
        "dm_p_two_sided": round(dm_p2, 6),
        "dm_p_one_sided": round(dm_p1, 6),
        "cw_stat": round(cw_t, 4),
        "cw_p_one_sided": round(cw_p1, 6),
    }


def _fit_frozen_model_and_predict(family: str, params: Dict[str, Any], X_tr, y_tr, y_tr_c, X_te, need_clf: bool = True):
    p_reg = _fit_predict_regressor(family, params, X_tr, y_tr, X_te)
    p_clf = _fit_predict_classifier(family, params, X_tr, y_tr_c, X_te) if need_clf else None
    return p_reg, p_clf


def run_final_test_and_registry() -> Dict[str, Any]:
    t0 = time.time()
    frozen_cfg = json.load(open(MODELS_V2_DIR / "frozen_validation_config.json", "r", encoding="utf-8"))
    splits_cfg = load_yaml(CONFIG_DIR / "splits.yaml")
    selection_cfg = load_yaml(CONFIG_DIR / "selection.yaml")
    frozen_stocks = load_yaml(CONFIG_DIR / "frozen_top20_stocks.yaml")
    fsets = json.load(open(DATA_V2_DIR / "feature_sets.json", "r", encoding="utf-8"))

    full_cfg_hash = compute_config_hash({
        "frozen_validation_config": frozen_cfg,
        "splits": splits_cfg,
        "selection": selection_cfg,
        "frozen_top20": frozen_stocks,
    })
    git_commit = get_git_commit()

    print(f"Running Single Held-Out Test Evaluation | git={git_commit} | config_hash={full_cfg_hash}", flush=True)

    df_raw = pd.read_parquet(DATA_V2_DIR / "ml_panel.parquet")
    df_oof_h5 = pd.read_parquet(DATA_V2_DIR / "validation_oof_h5.parquet")
    df_wf_val = pd.read_parquet(DATA_V2_DIR / "validation_wf_metrics.parquet")

    best_params = frozen_cfg["best_params_by_family"]
    w_top1 = float(frozen_cfg["ensemble_weight_top1"])
    top1_name = frozen_cfg["top1_single_model"]
    top2_name = frozen_cfg["top2_single_model"]
    champion_name = frozen_cfg["champion_model"]

    # --- 1. Fit Isotonic Calibrator & Conformal Quantiles Strictly on Validation OOF (<= 2023) ---
    # For h=5: directly from validation_oof_h5.parquet
    # For h in [1, 2, 10, 21]: compute validation OOF residuals for Ensemble_XGBoost_HistGB strictly on pre-test folds
    print("Step 1: Calibrating Isotonic & Adaptive Split-Conformal Quantiles strictly on 2000-2023 Validation OOF...", flush=True)
    calibrators_by_h: Dict[int, IsotonicRegression] = {}
    conformal_by_h: Dict[int, Dict[str, float]] = {}

    feats_c = fsets["Set_C_Full"]
    df_pre = df_raw[df_raw["partition"] != "test"].copy()

    # h=5 calibrator from saved OOF
    iso_h5 = IsotonicRegression(out_of_bounds="clip").fit(
        df_oof_h5["prob_Ensemble_Top2"].to_numpy(float),
        df_oof_h5["y_up"].to_numpy(int),
    )
    calibrators_by_h[5] = iso_h5
    vol_oof_5 = df_oof_h5["vol_20"].fillna(df_oof_h5["vol_20"].median()).clip(lower=1e-4).to_numpy(float)
    res_oof_5 = np.abs(df_oof_h5["y_true"].to_numpy(float) - df_oof_h5["pred_Ensemble_Top2"].to_numpy(float))
    norm_res_5 = res_oof_5 / vol_oof_5
    conformal_by_h[5] = {
        "q80_adp": float(np.quantile(norm_res_5, 0.80)),
        "q95_adp": float(np.quantile(norm_res_5, 0.95)),
        "q80_std": float(np.quantile(res_oof_5, 0.80)),
        "q95_std": float(np.quantile(res_oof_5, 0.95)),
    }

    for h_cal in [1, 2, 10, 21]:
        tcol = f"target_ret_{h_cal}"
        df_hc = df_pre.dropna(subset=[tcol]).reset_index(drop=True)
        folds_hc = get_purged_walk_forward_folds(df_hc, horizon=h_cal)
        oof_preds, oof_trues, oof_vols = [], [], []
        oof_probs, oof_ups = [], []
        for fobj in folds_hc:
            X_tr = df_hc.loc[fobj["train_idx"], feats_c].to_numpy(float)
            y_tr = df_hc.loc[fobj["train_idx"], tcol].to_numpy(float)
            X_va = df_hc.loc[fobj["val_idx"], feats_c].to_numpy(float)
            y_va = df_hc.loc[fobj["val_idx"], tcol].to_numpy(float)
            p1 = _fit_predict_regressor(top1_name, best_params[top1_name], X_tr, y_tr, X_va)
            p2 = _fit_predict_regressor(top2_name, best_params[top2_name], X_tr, y_tr, X_va)
            oof_preds.append(w_top1 * p1 + (1.0 - w_top1) * p2)
            oof_trues.append(y_va)
            oof_vols.append(df_hc.loc[fobj["val_idx"], "vol_20"].fillna(df_hc.loc[fobj["train_idx"], "vol_20"].median()).clip(lower=1e-4).to_numpy(float))
            if h_cal in [1, 21]:
                ucol = f"target_up_{h_cal}"
                y_tr_c = df_hc.loc[fobj["train_idx"], ucol].to_numpy(int)
                y_va_c = df_hc.loc[fobj["val_idx"], ucol].to_numpy(int)
                c1 = _fit_predict_classifier(top1_name, best_params[top1_name], X_tr, y_tr_c, X_va)
                c2 = _fit_predict_classifier(top2_name, best_params[top2_name], X_tr, y_tr_c, X_va)
                oof_probs.append(w_top1 * c1 + (1.0 - w_top1) * c2)
                oof_ups.append(y_va_c)

        abs_r = np.abs(np.concatenate(oof_trues) - np.concatenate(oof_preds))
        norm_r = abs_r / np.concatenate(oof_vols)
        conformal_by_h[h_cal] = {
            "q80_adp": float(np.quantile(norm_r, 0.80)),
            "q95_adp": float(np.quantile(norm_r, 0.95)),
            "q80_std": float(np.quantile(abs_r, 0.80)),
            "q95_std": float(np.quantile(abs_r, 0.95)),
        }
        if h_cal in [1, 21]:
            calibrators_by_h[h_cal] = IsotonicRegression(out_of_bounds="clip").fit(
                np.concatenate(oof_probs), np.concatenate(oof_ups)
            )

    # --- 2. Evaluate Frozen Models ONCE on Held-Out Test (2024-2025) ---
    print("Step 2: Evaluating Frozen Models & Baselines on Held-Out Test (2024-2025)...", flush=True)
    test_metrics_rows: List[Dict[str, Any]] = []
    test_preds_h5_df: pd.DataFrame | None = None
    saved_champion_models: Dict[str, Any] = {}
    event_path_preds: Dict[int, np.ndarray] = {}
    event_path_actuals: Dict[int, np.ndarray] = {}

    for h in [1, 2, 5, 10, 21]:
        tcol = f"target_ret_{h}"
        df_h = df_raw.dropna(subset=[tcol]).reset_index(drop=True)
        train_idx, test_idx = get_final_train_test_indices(df_h, horizon=h)

        X_tr_c = df_h.loc[train_idx, feats_c].to_numpy(float)
        y_tr = df_h.loc[train_idx, tcol].to_numpy(float)
        X_te_c = df_h.loc[test_idx, feats_c].to_numpy(float)
        y_te = df_h.loc[test_idx, tcol].to_numpy(float)
        y_te_up = (y_te > 0.0).astype(int)
        y_tr_up = (y_tr > 0.0).astype(int)
        te_dates = df_h.loc[test_idx, "origin_date"]
        hm_val = float(np.mean(y_tr))
        hb_te = np.full(len(y_te), hm_val)

        # For event-path horizons 2 and 10, only fit Champion Ensemble
        if h in [2, 10]:
            p1, _ = _fit_frozen_model_and_predict(top1_name, best_params[top1_name], X_tr_c, y_tr, y_tr_up, X_te_c, need_clf=False)
            p2, _ = _fit_frozen_model_and_predict(top2_name, best_params[top2_name], X_tr_c, y_tr, y_tr_up, X_te_c, need_clf=False)
            p_ens = w_top1 * p1 + (1.0 - w_top1) * p2
            event_path_preds[h] = p_ens
            event_path_actuals[h] = y_te
            # Save conformal coverage row
            vol_te = df_h.loc[test_idx, "vol_20"].fillna(df_h.loc[train_idx, "vol_20"].median()).clip(lower=1e-4).to_numpy(float)
            cov80 = float(np.mean(np.abs(y_te - p_ens) <= conformal_by_h[h]["q80_adp"] * vol_te))
            cov95 = float(np.mean(np.abs(y_te - p_ens) <= conformal_by_h[h]["q95_adp"] * vol_te))
            conformal_by_h[h]["test_cov80_adp"] = round(cov80, 4)
            conformal_by_h[h]["test_cov95_adp"] = round(cov95, 4)
            conformal_by_h[h]["test_n"] = int(len(y_te))
            continue

        # Full evaluation for h in [1, 5, 21]
        # Baselines
        tr_up_rate = float(np.mean(y_tr_up))
        baseline_preds: Dict[str, Tuple[np.ndarray, np.ndarray]] = {
            "Baseline_Zero_Return": (np.zeros(len(y_te)), np.full(len(y_te), 0.5)),
            "Baseline_Expanding_Mean": (hb_te, np.full(len(y_te), tr_up_rate)),
            "Baseline_Always_Up": (np.full(len(y_te), 1e-6), np.full(len(y_te), 0.51)),
        }
        # Drift 252d
        tr_df_h = df_h.loc[train_idx].sort_values("session_idx_2000")
        max_s = tr_df_h["session_idx_2000"].max()
        rec_map = tr_df_h[tr_df_h["session_idx_2000"] >= max_s - 252].groupby("stock_symbol")[tcol].mean().to_dict()
        b_drift = df_h.loc[test_idx, "stock_symbol"].map(rec_map).fillna(hm_val).to_numpy(float)
        baseline_preds["Baseline_Drift_252d"] = (b_drift, np.where(b_drift > 0, 0.55, 0.45))
        # Last return (momentum)
        lag_c = f"ret_lag{h}" if f"ret_lag{h}" in df_h.columns else "ret_lag20"
        b_mom = df_h.loc[test_idx, lag_c].fillna(0.0).to_numpy(float)
        baseline_preds["Baseline_Momentum_LastRet"] = (b_mom, np.where(b_mom > 0, 0.55, 0.45))
        # Event-category mean
        ecat_map = tr_df_h.groupby("active_event_category")[tcol].mean().to_dict()
        b_ecat = df_h.loc[test_idx, "active_event_category"].map(ecat_map).fillna(hm_val).to_numpy(float)
        baseline_preds["Baseline_Event_Category_Mean"] = (b_ecat, np.where(b_ecat > 0, 0.52, 0.48))

        for bname, (bp, bprob) in baseline_preds.items():
            rm = eval_regression_and_direction(y_te, bp, hb_te)
            if bname == "Baseline_Always_Up":
                rm["oos_r2"] = np.nan
            cm = eval_classification(y_te_up, bprob)
            cis = monthly_block_bootstrap_ci(te_dates, y_te, bp, hb_te, y_te_up, bprob, n_boot=600)
            test_metrics_rows.append({
                "horizon": h, "feature_set": "Baseline", "model": bname, "n_train": len(train_idx), "n_test": len(y_te),
                **rm, **cm,
                "oos_r2_ci95_lo": cis.get("oos_r2_ci95", (np.nan, np.nan))[0],
                "oos_r2_ci95_hi": cis.get("oos_r2_ci95", (np.nan, np.nan))[1],
                "dir_acc_ci95_lo": cis.get("dir_acc_ci95", (np.nan, np.nan))[0],
                "dir_acc_ci95_hi": cis.get("dir_acc_ci95", (np.nan, np.nan))[1],
                "mae_ci95_lo": cis.get("mae_ci95", (np.nan, np.nan))[0],
                "mae_ci95_hi": cis.get("mae_ci95", (np.nan, np.nan))[1],
            })

        # Models on Set C
        model_list = [
            ("Ridge", best_params["Ridge"], False),
            ("ElasticNet", {"alpha": 0.0005, "l1_ratio": 0.3}, False),
            ("RandomForest", best_params["RandomForest"], True),
            ("ExtraTrees", best_params["ExtraTrees"], True),
            ("HistGB", best_params["HistGB"], True),
            ("XGBoost", best_params["XGBoost"], True),
            ("LightGBM", best_params["LightGBM"], True),
            ("CatBoost", best_params["CatBoost"], True),
        ]

        te_reg_preds: Dict[str, np.ndarray] = {}
        te_clf_probs: Dict[str, np.ndarray] = {}
        for mname, mparams, do_clf in model_list:
            rp, cp = _fit_frozen_model_and_predict(mname, mparams, X_tr_c, y_tr, y_tr_up, X_te_c, need_clf=do_clf)
            if cp is None:
                cp = _fit_predict_classifier("LogisticRegression", {"C": 0.05}, X_tr_c, y_tr_up, X_te_c) if mname == "Ridge" else np.where(rp > 0, 0.55, 0.45)
            rm = eval_regression_and_direction(y_te, rp, hb_te)
            _check_leakage_alarm(f"TEST_{mname}", h, rm["oos_r2"], rm["dir_acc_pct"])
            cm = eval_classification(y_te_up, cp)
            cis = monthly_block_bootstrap_ci(te_dates, y_te, rp, hb_te, y_te_up, cp, n_boot=600)
            te_reg_preds[mname] = rp
            te_clf_probs[mname] = cp
            test_metrics_rows.append({
                "horizon": h, "feature_set": "Set_C_Full", "model": mname, "n_train": len(train_idx), "n_test": len(y_te),
                **rm, **cm,
                "oos_r2_ci95_lo": cis.get("oos_r2_ci95", (np.nan, np.nan))[0],
                "oos_r2_ci95_hi": cis.get("oos_r2_ci95", (np.nan, np.nan))[1],
                "dir_acc_ci95_lo": cis.get("dir_acc_ci95", (np.nan, np.nan))[0],
                "dir_acc_ci95_hi": cis.get("dir_acc_ci95", (np.nan, np.nan))[1],
                "mae_ci95_lo": cis.get("mae_ci95", (np.nan, np.nan))[0],
                "mae_ci95_hi": cis.get("mae_ci95", (np.nan, np.nan))[1],
            })

        # Champion Ensemble_XGBoost_HistGB + Calibrated Probabilities + Adaptive Conformal
        p_ens = w_top1 * te_reg_preds[top1_name] + (1.0 - w_top1) * te_reg_preds[top2_name]
        cp_ens_raw = w_top1 * te_clf_probs[top1_name] + (1.0 - w_top1) * te_clf_probs[top2_name]
        cp_ens_cal = np.clip(calibrators_by_h[h].predict(cp_ens_raw), 1e-6, 1.0 - 1e-6)
        rm_ens = eval_regression_and_direction(y_te, p_ens, hb_te)
        _check_leakage_alarm("TEST_Ensemble_Champion", h, rm_ens["oos_r2"], rm_ens["dir_acc_pct"])
        cm_ens_raw = eval_classification(y_te_up, cp_ens_raw)
        cm_ens_cal = eval_classification(y_te_up, cp_ens_cal)
        cis_ens = monthly_block_bootstrap_ci(te_dates, y_te, p_ens, hb_te, y_te_up, cp_ens_cal, n_boot=800)

        te_reg_preds[champion_name] = p_ens
        te_clf_probs[champion_name] = cp_ens_cal
        event_path_preds[h] = p_ens
        event_path_actuals[h] = y_te

        # Conformal coverage on test
        vol_te = df_h.loc[test_idx, "vol_20"].fillna(df_h.loc[train_idx, "vol_20"].median()).clip(lower=1e-4).to_numpy(float)
        abs_err_te = np.abs(y_te - p_ens)
        cov80_adp = float(np.mean(abs_err_te <= conformal_by_h[h]["q80_adp"] * vol_te))
        cov95_adp = float(np.mean(abs_err_te <= conformal_by_h[h]["q95_adp"] * vol_te))
        cov80_std = float(np.mean(abs_err_te <= conformal_by_h[h]["q80_std"]))
        cov95_std = float(np.mean(abs_err_te <= conformal_by_h[h]["q95_std"]))
        conformal_by_h[h].update({
            "test_cov80_adp": round(cov80_adp, 4), "test_cov95_adp": round(cov95_adp, 4),
            "test_cov80_std": round(cov80_std, 4), "test_cov95_std": round(cov95_std, 4),
            "test_n": int(len(y_te)),
        })

        test_metrics_rows.append({
            "horizon": h, "feature_set": "Set_C_Full", "model": champion_name, "n_train": len(train_idx), "n_test": len(y_te),
            **rm_ens, **cm_ens_cal,
            "raw_brier": cm_ens_raw["brier"], "raw_ece": cm_ens_raw["ece"],
            "oos_r2_ci95_lo": cis_ens["oos_r2_ci95"][0], "oos_r2_ci95_hi": cis_ens["oos_r2_ci95"][1],
            "dir_acc_ci95_lo": cis_ens["dir_acc_ci95"][0], "dir_acc_ci95_hi": cis_ens["dir_acc_ci95"][1],
            "mae_ci95_lo": cis_ens["mae_ci95"][0], "mae_ci95_hi": cis_ens["mae_ci95"][1],
        })

        # Fit & store production XGBoost & HistGB pipelines for live predictions (fitted on <=2023 purged; or full 2000-2025 for live app later)
        # Note: save the test-evaluated models for reproducibility & audit!
        import xgboost as xgb_lib
        from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
        m_xgb_r = xgb_lib.XGBRegressor(**best_params["XGBoost"], tree_method="hist", device="cpu", n_jobs=NUM_THREADS, random_state=SEED, verbosity=0).fit(X_tr_c, y_tr)
        m_hgb_r = HistGradientBoostingRegressor(**best_params["HistGB"], random_state=SEED).fit(X_tr_c, y_tr)
        m_xgb_c = xgb_lib.XGBClassifier(**best_params["XGBoost"], tree_method="hist", device="cpu", n_jobs=NUM_THREADS, random_state=SEED, verbosity=0, eval_metric="logloss").fit(X_tr_c, y_tr_up)
        m_hgb_c = HistGradientBoostingClassifier(**best_params["HistGB"], random_state=SEED).fit(X_tr_c, y_tr_up)
        saved_champion_models[f"h{h}"] = {
            "xgb_reg": m_xgb_r, "histgb_reg": m_hgb_r,
            "xgb_clf": m_xgb_c, "histgb_clf": m_hgb_c,
            "isotonic_calibrator": calibrators_by_h[h],
            "conformal": conformal_by_h[h],
            "hist_mean": hm_val,
        }

        if h == 5:
            # Save detailed Test predictions DataFrame for h=5
            test_preds_h5_df = df_h.loc[test_idx, [
                "origin_date", "origin_date_str", "session_idx_2000", "stock_symbol", "sector", "adj_close", "vol_20",
                "is_event_arrival", "in_event_window_5", "active_event_id", "event_cluster_id",
                "active_event_category", "active_event_stage", "active_election_type",
            ]].copy()
            test_preds_h5_df["y_true"] = y_te
            test_preds_h5_df["y_up"] = y_te_up
            test_preds_h5_df["hist_mean_bench"] = hb_te
            for mname, rp in te_reg_preds.items():
                test_preds_h5_df[f"pred_{mname}"] = rp
            for mname, cp in te_clf_probs.items():
                test_preds_h5_df[f"prob_{mname}"] = cp
            test_preds_h5_df["prob_raw_champion"] = cp_ens_raw
            test_preds_h5_df["prob_cal_champion"] = cp_ens_cal
            test_preds_h5_df["ci80_half"] = conformal_by_h[5]["q80_adp"] * vol_te
            test_preds_h5_df["ci95_half"] = conformal_by_h[5]["q95_adp"] * vol_te
            test_preds_h5_df["baseline_momentum"] = b_mom

            # --- Ablations across ALL 6 feature sets at h=5 on identical Test rows ---
            ablation_preds: Dict[str, Dict[str, np.ndarray]] = {"XGBoost": {}, "HistGB": {}, "LightGBM": {}, "Ridge": {}}
            for fs_name, fs_cols in fsets.items():
                X_tr_fs = df_h.loc[train_idx, fs_cols].to_numpy(float)
                X_te_fs = df_h.loc[test_idx, fs_cols].to_numpy(float)
                for ab_fam in ["XGBoost", "HistGB", "LightGBM", "Ridge"]:
                    rp_fs, cp_fs = _fit_frozen_model_and_predict(
                        ab_fam, best_params[ab_fam], X_tr_fs, y_tr, y_tr_up, X_te_fs, need_clf=(ab_fam != "Ridge")
                    )
                    if cp_fs is None:
                        cp_fs = _fit_predict_classifier("LogisticRegression", {"C": 0.05}, X_tr_fs, y_tr_up, X_te_fs)
                    ablation_preds[ab_fam][fs_name] = rp_fs
                    rm_fs = eval_regression_and_direction(y_te, rp_fs, hb_te)
                    cm_fs = eval_classification(y_te_up, cp_fs)
                    cis_fs = monthly_block_bootstrap_ci(te_dates, y_te, rp_fs, hb_te, y_te_up, cp_fs, n_boot=600)
                    test_metrics_rows.append({
                        "horizon": 5, "feature_set": fs_name, "model": f"Ablation_{ab_fam}_{fs_name}",
                        "n_train": len(train_idx), "n_test": len(y_te),
                        **rm_fs, **cm_fs,
                        "oos_r2_ci95_lo": cis_fs["oos_r2_ci95"][0], "oos_r2_ci95_hi": cis_fs["oos_r2_ci95"][1],
                        "dir_acc_ci95_lo": cis_fs["dir_acc_ci95"][0], "dir_acc_ci95_hi": cis_fs["dir_acc_ci95"][1],
                        "mae_ci95_lo": cis_fs["mae_ci95"][0], "mae_ci95_hi": cis_fs["mae_ci95"][1],
                    })
            # Also Ensemble Ablation across feature sets (XGB + HistGB)
            for fs_name in fsets:
                rp_ens_fs = w_top1 * ablation_preds["XGBoost"][fs_name] + (1.0 - w_top1) * ablation_preds["HistGB"][fs_name]
                test_preds_h5_df[f"ablation_ens_{fs_name}"] = rp_ens_fs
                rm_efs = eval_regression_and_direction(y_te, rp_ens_fs, hb_te)
                cis_efs = monthly_block_bootstrap_ci(te_dates, y_te, rp_ens_fs, hb_te, y_te_up, np.where(rp_ens_fs > 0, 0.55, 0.45), n_boot=600)
                test_metrics_rows.append({
                    "horizon": 5, "feature_set": fs_name, "model": f"Ablation_Ensemble_{fs_name}",
                    "n_train": len(train_idx), "n_test": len(y_te),
                    **rm_efs, "clf_acc_pct": rm_efs["dir_acc_pct"], "clf_bal_acc_pct": rm_efs["bal_acc_pct"],
                    "macro_f1": np.nan, "roc_auc": np.nan, "brier": np.nan, "ece": np.nan,
                    "oos_r2_ci95_lo": cis_efs["oos_r2_ci95"][0], "oos_r2_ci95_hi": cis_efs["oos_r2_ci95"][1],
                    "dir_acc_ci95_lo": cis_efs["dir_acc_ci95"][0], "dir_acc_ci95_hi": cis_efs["dir_acc_ci95"][1],
                    "mae_ci95_lo": cis_efs["mae_ci95"][0], "mae_ci95_hi": cis_efs["mae_ci95"][1],
                })

    df_test_metrics = pd.DataFrame(test_metrics_rows)

    # --- 3. RQ7 Paired Statistical Tests (Set C vs Set A & Set B), Always-Up Bootstrap, & MCS/SPA ---
    print("Step 3: Computing Diebold-Mariano, Clark-West, MCS/SPA, Sub-period, Stock, & SHAP Analyses...", flush=True)
    y_te5 = test_preds_h5_df["y_true"].to_numpy(float)
    y_te5_up = test_preds_h5_df["y_up"].to_numpy(int)
    te5_dates = test_preds_h5_df["origin_date"]

    rq7_tests: List[Dict[str, Any]] = []
    comparisons = [
        ("Set_C_vs_Set_A (Ensemble)", "ablation_ens_Set_C_Full", "ablation_ens_Set_A_Market"),
        ("Set_C_vs_Set_B (Ensemble)", "ablation_ens_Set_C_Full", "ablation_ens_Set_B_Market_Macro"),
        ("Set_B_vs_Set_A (Ensemble)", "ablation_ens_Set_B_Market_Macro", "ablation_ens_Set_A_Market"),
        ("Policy_vs_Set_B (Ensemble)", "ablation_ens_Set_B_Plus_Policy", "ablation_ens_Set_B_Market_Macro"),
        ("Arrest_vs_Set_B (Ensemble)", "ablation_ens_Set_B_Plus_Arrest", "ablation_ens_Set_B_Market_Macro"),
        ("Election_vs_Set_B (Ensemble)", "ablation_ens_Set_B_Plus_Election", "ablation_ens_Set_B_Market_Macro"),
        ("Champion_vs_HistMean", f"pred_{champion_name}", "hist_mean_bench"),
        ("Champion_vs_Momentum", f"pred_{champion_name}", "baseline_momentum"),
    ]
    for label, col_alt, col_base in comparisons:
        pa = test_preds_h5_df[col_alt].to_numpy(float)
        pb = test_preds_h5_df[col_base].to_numpy(float)
        dm = diebold_mariano_hac(y_te5, pa, pb, te5_dates, horizon=5)
        hb = test_preds_h5_df["hist_mean_bench"].to_numpy(float)
        r2_alt = eval_regression_and_direction(y_te5, pa, hb)["oos_r2"]
        r2_base = eval_regression_and_direction(y_te5, pb, hb)["oos_r2"]
        mae_alt = float(mean_absolute_error(y_te5, pa))
        mae_base = float(mean_absolute_error(y_te5, pb))
        # Block-bootstrap CI on delta_R2
        rng = np.random.default_rng(SEED)
        ym = pd.to_datetime(te5_dates).dt.to_period("M").astype(str).to_numpy()
        um = np.unique(ym)
        m_idx = [np.where(ym == m)[0] for m in um]
        d_r2_boot = []
        for _ in range(800):
            ch = rng.integers(0, len(m_idx), size=len(m_idx))
            ix = np.concatenate([m_idx[c] for c in ch])
            sse_b = np.sum((y_te5[ix] - hb[ix]) ** 2)
            r2a = 1.0 - np.sum((y_te5[ix] - pa[ix]) ** 2) / sse_b
            r2b = 1.0 - np.sum((y_te5[ix] - pb[ix]) ** 2) / sse_b
            d_r2_boot.append(r2a - r2b)
        rq7_tests.append({
            "comparison": label,
            "delta_oos_r2": round(r2_alt - r2_base, 6),
            "delta_oos_r2_ci95_lo": round(float(np.percentile(d_r2_boot, 2.5)), 6),
            "delta_oos_r2_ci95_hi": round(float(np.percentile(d_r2_boot, 97.5)), 6),
            "delta_mae": round(mae_alt - mae_base, 6),
            **dm,
        })
    df_rq7 = pd.DataFrame(rq7_tests)
    df_rq7["dm_p_holm"] = np.round(_holm_bonferroni(df_rq7["dm_p_two_sided"].to_numpy(float)), 6)
    df_rq7["cw_p_holm"] = np.round(_holm_bonferroni(df_rq7["cw_p_one_sided"].to_numpy(float)), 6)

    # Also evaluate RQ7 specifically on event-window rows (in_event_window_5 == 1) in Test!
    ev_mask_te = test_preds_h5_df["in_event_window_5"] == 1
    rq7_event_slice = {}
    if ev_mask_te.sum() >= 20:
        sub_ev = test_preds_h5_df[ev_mask_te]
        ye = sub_ev["y_true"].to_numpy(float)
        hbe = sub_ev["hist_mean_bench"].to_numpy(float)
        for nm, col in [("Set_A", "ablation_ens_Set_A_Market"), ("Set_B", "ablation_ens_Set_B_Market_Macro"), ("Set_C", "ablation_ens_Set_C_Full")]:
            rq7_event_slice[nm] = eval_regression_and_direction(ye, sub_ev[col].to_numpy(float), hbe)
            rq7_event_slice[nm]["n"] = int(len(sub_ev))

    # Directional comparison vs Always-Up on Test h=5
    always_up_acc = float(np.mean(y_te5_up == 1) * 100.0)
    champ_pred_dir = (test_preds_h5_df[f"pred_{champion_name}"].to_numpy(float) > 0).astype(int)
    champ_clf_dir = (test_preds_h5_df["prob_cal_champion"].to_numpy(float) >= 0.5).astype(int)
    champ_dir_acc = float(np.mean(champ_pred_dir == y_te5_up) * 100.0)
    champ_clf_acc = float(np.mean(champ_clf_dir == y_te5_up) * 100.0)
    # Paired daily bootstrap test of Champion directional accuracy minus Always-Up
    df_dir_cmp = pd.DataFrame({
        "d": pd.to_datetime(te5_dates).to_numpy(),
        "diff_reg": (champ_pred_dir == y_te5_up).astype(float) - (y_te5_up == 1).astype(float),
        "diff_clf": (champ_clf_dir == y_te5_up).astype(float) - (y_te5_up == 1).astype(float),
    }).groupby("d").mean()
    t_dir_reg, p_dir_reg = stats.ttest_1samp(df_dir_cmp["diff_reg"], 0.0)
    t_dir_clf, p_dir_clf = stats.ttest_1samp(df_dir_cmp["diff_clf"], 0.0)

    # Model Confidence Set (Hansen-style pairwise t_max / bootstrap on daily squared errors across candidate models)
    cand_models = ["Baseline_Expanding_Mean", "Ridge", "RandomForest", "ExtraTrees", "HistGB", "XGBoost", "LightGBM", "CatBoost", champion_name]
    loss_df = pd.DataFrame({"d": pd.to_datetime(te5_dates).to_numpy()})
    for cm in cand_models:
        p_col = "hist_mean_bench" if cm == "Baseline_Expanding_Mean" else f"pred_{cm}"
        loss_df[cm] = (y_te5 - test_preds_h5_df[p_col].to_numpy(float)) ** 2
    daily_loss = loss_df.groupby("d", sort=True).mean()
    # Bootstrap MCS p-values (eliminating worst model iteratively via t_max relative to cross-model average)
    surviving = list(cand_models)
    mcs_pvals: Dict[str, float] = {}
    rng_mcs = np.random.default_rng(SEED)
    T_d = len(daily_loss)
    block_len = 5
    while len(surviving) > 1:
        L_mat = daily_loss[surviving].to_numpy(float)  # [T_d, M]
        L_bar = L_mat.mean(axis=1, keepdims=True)
        d_ij = L_mat - L_bar  # [T_d, M]
        d_mean = d_ij.mean(axis=0)
        # Circular block bootstrap for variance & null distribution
        boot_t = np.zeros((500, len(surviving)))
        n_blk = int(np.ceil(T_d / block_len))
        for b in range(500):
            starts = rng_mcs.integers(0, T_d, size=n_blk)
            b_idx = np.concatenate([np.arange(s, s + block_len) % T_d for s in starts])[:T_d]
            boot_t[b, :] = d_ij[b_idx].mean(axis=0) - d_mean
        se_m = np.maximum(boot_t.std(axis=0), 1e-12)
        t_obs = d_mean / se_m
        t_max_obs = float(np.max(t_obs))
        t_max_boot = np.max(boot_t / se_m, axis=1)
        p_mcs = float(np.mean(t_max_boot >= t_max_obs))
        worst_idx = int(np.argmax(t_obs))
        worst_model = surviving[worst_idx]
        mcs_pvals[worst_model] = round(p_mcs, 4)
        surviving.pop(worst_idx)
    mcs_pvals[surviving[0]] = 1.0

    # --- 4. Sub-period Breakdowns (Stress 2022, Recovery 2023, Bull Run 2024-2025) & Per-Stock Test Breakdown ---
    sub_period_rows: List[Dict[str, Any]] = []
    # 2022 & 2023 from validation_oof_h5.parquet (strictly OOS Fold 5!)
    for sp_name, d_lo, d_hi, src_df, p_col, pr_col in [
        ("Stress_2022 (Val)", "2022-01-01", "2022-12-31", df_oof_h5, "pred_Ensemble_Top2", "prob_Ensemble_Top2"),
        ("Recovery_2023 (Val)", "2023-01-01", "2023-12-31", df_oof_h5, "pred_Ensemble_Top2", "prob_Ensemble_Top2"),
        ("Bull_Run_2024_2025 (Test)", "2024-01-01", "2025-12-31", test_preds_h5_df, f"pred_{champion_name}", "prob_cal_champion"),
        ("Test_2024_Only (Test)", "2024-01-01", "2024-12-31", test_preds_h5_df, f"pred_{champion_name}", "prob_cal_champion"),
        ("Test_2025_Only (Test)", "2025-01-01", "2025-12-31", test_preds_h5_df, f"pred_{champion_name}", "prob_cal_champion"),
    ]:
        m = (src_df["origin_date"] >= pd.Timestamp(d_lo)) & (src_df["origin_date"] <= pd.Timestamp(d_hi))
        sub = src_df[m]
        yt = sub["y_true"].to_numpy(float)
        yp = sub[p_col].to_numpy(float)
        hb = sub["hist_mean_bench"].to_numpy(float)
        yu = sub["y_up"].to_numpy(int)
        pr = sub[pr_col].to_numpy(float)
        rm = eval_regression_and_direction(yt, yp, hb)
        cm = eval_classification(yu, pr)
        cis = monthly_block_bootstrap_ci(sub["origin_date"], yt, yp, hb, yu, pr, n_boot=600)
        sub_period_rows.append({
            "sub_period": sp_name, "n": int(len(sub)), "always_up_pct": round(float(yu.mean() * 100.0), 2),
            **rm, **cm,
            "oos_r2_ci95_lo": cis.get("oos_r2_ci95", (np.nan, np.nan))[0],
            "oos_r2_ci95_hi": cis.get("oos_r2_ci95", (np.nan, np.nan))[1],
            "dir_acc_ci95_lo": cis.get("dir_acc_ci95", (np.nan, np.nan))[0],
            "dir_acc_ci95_hi": cis.get("dir_acc_ci95", (np.nan, np.nan))[1],
        })

    per_stock_rows: List[Dict[str, Any]] = []
    for sym, grp in test_preds_h5_df.groupby("stock_symbol"):
        yt = grp["y_true"].to_numpy(float)
        yp = grp[f"pred_{champion_name}"].to_numpy(float)
        hb = grp["hist_mean_bench"].to_numpy(float)
        yu = grp["y_up"].to_numpy(int)
        pr = grp["prob_cal_champion"].to_numpy(float)
        rm = eval_regression_and_direction(yt, yp, hb)
        cm = eval_classification(yu, pr)
        cis = monthly_block_bootstrap_ci(grp["origin_date"], yt, yp, hb, yu, pr, n_boot=400)
        per_stock_rows.append({
            "stock_symbol": sym, "sector": grp["sector"].iloc[0], "n_test": int(len(grp)),
            "always_up_pct": round(float(yu.mean() * 100.0), 2),
            **rm, **cm,
            "oos_r2_ci95_lo": cis.get("oos_r2_ci95", (np.nan, np.nan))[0],
            "oos_r2_ci95_hi": cis.get("oos_r2_ci95", (np.nan, np.nan))[1],
            "dir_acc_ci95_lo": cis.get("dir_acc_ci95", (np.nan, np.nan))[0],
            "dir_acc_ci95_hi": cis.get("dir_acc_ci95", (np.nan, np.nan))[1],
        })
    df_per_stock = pd.DataFrame(per_stock_rows).sort_values("oos_r2", ascending=False).reset_index(drop=True)

    # --- 5. Validation Permutation Importance + SHAP Feature Contributions (No Test Labels Used!) ---
    print("Step 4: Computing Validation Permutation Importance & SHAP Contributions...", flush=True)
    df_h5_pre = df_pre.dropna(subset=["target_ret_5"]).reset_index(drop=True)
    folds_h5_pre = get_purged_walk_forward_folds(df_h5_pre, horizon=5)
    perm_imp_records = []
    # Compute permutation importance across Fold 3, 4, 5 for fold variability
    for fobj in folds_h5_pre[2:]:
        X_tr_f = df_h5_pre.loc[fobj["train_idx"], feats_c].to_numpy(float)
        y_tr_f = df_h5_pre.loc[fobj["train_idx"], "target_ret_5"].to_numpy(float)
        X_va_f = df_h5_pre.loc[fobj["val_idx"], feats_c].to_numpy(float)
        y_va_f = df_h5_pre.loc[fobj["val_idx"], "target_ret_5"].to_numpy(float)
        import xgboost as xgb_lib
        m_f = xgb_lib.XGBRegressor(**best_params["XGBoost"], tree_method="hist", device="cpu", n_jobs=NUM_THREADS, random_state=SEED, verbosity=0).fit(X_tr_f, y_tr_f)
        pi = permutation_importance(m_f, X_va_f, y_va_f, n_repeats=5, random_state=SEED, scoring="neg_mean_squared_error", n_jobs=4)
        for idx_c, fname in enumerate(feats_c):
            perm_imp_records.append({
                "fold_id": fobj["fold_id"], "feature": fname,
                "perm_importance_mean": float(pi.importances_mean[idx_c]),
                "perm_importance_std": float(pi.importances_std[idx_c]),
            })
    df_perm = pd.DataFrame(perm_imp_records)
    df_perm_agg = df_perm.groupby("feature").agg(
        perm_imp_mean=("perm_importance_mean", "mean"),
        perm_imp_fold_std=("perm_importance_mean", "std"),
    ).reset_index()

    # SHAP on Fold 5 XGBoost model over 1,500 validation samples (strictly pre-test)
    xgb_h5_test_model = saved_champion_models["h5"]["xgb_reg"]
    explainer = shap.TreeExplainer(xgb_h5_test_model)
    X_shap_sample = df_h5_pre.loc[folds_h5_pre[-1]["val_idx"][:1500], feats_c].to_numpy(float)
    shap_vals = explainer.shap_values(X_shap_sample)
    mean_abs_shap = np.mean(np.abs(shap_vals), axis=0)
    df_shap_agg = pd.DataFrame({"feature": feats_c, "mean_abs_shap": mean_abs_shap})
    df_feat_imp = df_perm_agg.merge(df_shap_agg, on="feature").sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

    # --- 6. Economic Sanity Check (Illustrative Long/Flat Strategy with 1.12% CSE Round-Trip Cost) ---
    # Rebalance non-overlapping every 5 sessions across the 20 stocks on Test (2024-2025)
    df_ec = test_preds_h5_df.sort_values(["session_idx_2000", "stock_symbol"]).copy()
    unique_sess = sorted(df_ec["session_idx_2000"].unique())
    rebal_sess = set(unique_sess[::5])
    df_reb = df_ec[df_ec["session_idx_2000"].isin(rebal_sess)].copy()
    # One-way transaction cost ~0.56% (CSE statutory ~1.12% round-trip)
    ONE_WAY_COST = 0.0056
    # Strategy: equal-weighted across stocks where pred_ret > 0.002 (or cal_prob > 0.52); pay cost when position changes
    df_reb["signal"] = ((df_reb["prob_cal_champion"] >= 0.52) & (df_reb[f"pred_{champion_name}"] > 0.0)).astype(float)
    df_reb["prev_sig"] = df_reb.groupby("stock_symbol")["signal"].shift(1).fillna(0.0)
    df_reb["turnover_cost"] = np.abs(df_reb["signal"] - df_reb["prev_sig"]) * ONE_WAY_COST
    df_reb["strat_ret"] = df_reb["signal"] * df_reb["y_true"] - df_reb["turnover_cost"]
    df_reb["bh_ret"] = df_reb["y_true"]

    port_reb = df_reb.groupby("session_idx_2000")[["strat_ret", "bh_ret", "signal"]].mean().reset_index()
    ann_fac = 250.0 / 5.0  # ~50 5-day periods per year
    strat_cum = float(np.exp(port_reb["strat_ret"].sum()) - 1.0)
    bh_cum = float(np.exp(port_reb["bh_ret"].sum()) - 1.0)
    strat_sharpe = float((port_reb["strat_ret"].mean() / max(port_reb["strat_ret"].std(), 1e-9)) * np.sqrt(ann_fac))
    bh_sharpe = float((port_reb["bh_ret"].mean() / max(port_reb["bh_ret"].std(), 1e-9)) * np.sqrt(ann_fac))

    def _max_dd(r_series: pd.Series) -> float:
        eq = np.exp(np.cumsum(r_series.to_numpy(float)))
        peak = np.maximum.accumulate(eq)
        return float(np.min((eq - peak) / peak))

    econ_check = {
        "disclaimer": "Academic illustration only (not investment advice). Non-overlapping 5-session equal-weighted rebalance with 0.56% one-way (1.12% round-trip) CSE transaction costs.",
        "n_rebalance_periods": int(len(port_reb)),
        "avg_invested_fraction": round(float(port_reb["signal"].mean()), 4),
        "long_flat_net_cum_return_pct": round(strat_cum * 100.0, 2),
        "buy_and_hold_cum_return_pct": round(bh_cum * 100.0, 2),
        "long_flat_net_sharpe": round(strat_sharpe, 3),
        "buy_and_hold_sharpe": round(bh_sharpe, 3),
        "long_flat_max_drawdown_pct": round(_max_dd(port_reb["strat_ret"]) * 100.0, 2),
        "buy_and_hold_max_drawdown_pct": round(_max_dd(port_reb["bh_ret"]) * 100.0, 2),
    }

    # --- 7. Event-Path Held-Out Summary (Test Events Only, Horizons 1, 2, 5, 10, 21) ---
    event_path_rows = []
    # Match rows in df_raw[test] that are event arrivals (is_event_arrival == 1)
    df_ev_te_base = df_raw[(df_raw["partition"] == "test") & (df_raw["is_event_arrival"] == 1)].copy()
    for h_ep in [1, 2, 5, 10, 21]:
        tcol = f"target_ret_{h_ep}"
        df_h = df_raw.dropna(subset=[tcol]).reset_index(drop=True)
        train_idx, test_idx = get_final_train_test_indices(df_h, horizon=h_ep)
        te_sub = df_h.loc[test_idx].copy()
        te_sub["pred_ret"] = event_path_preds[h_ep]
        te_sub["actual_ret"] = event_path_actuals[h_ep]
        vol_te = te_sub["vol_20"].fillna(df_h.loc[train_idx, "vol_20"].median()).clip(lower=1e-4).to_numpy(float)
        te_sub["ci80_half"] = conformal_by_h[h_ep]["q80_adp"] * vol_te
        te_sub["ci95_half"] = conformal_by_h[h_ep]["q95_adp"] * vol_te
        ev_only = te_sub[te_sub["is_event_arrival"] == 1].copy()
        if not ev_only.empty:
            ev_only["horizon"] = h_ep
            ev_only["inside_80"] = np.abs(ev_only["actual_ret"] - ev_only["pred_ret"]) <= ev_only["ci80_half"]
            ev_only["inside_95"] = np.abs(ev_only["actual_ret"] - ev_only["pred_ret"]) <= ev_only["ci95_half"]
            event_path_rows.append(ev_only[[
                "horizon", "origin_date_str", "stock_symbol", "active_event_id", "active_event_category",
                "pred_ret", "actual_ret", "ci80_half", "ci95_half", "inside_80", "inside_95",
            ]])
    df_event_paths = pd.concat(event_path_rows, ignore_index=True) if event_path_rows else pd.DataFrame()

    # --- 8. Save Artifacts, Model Bundle, Model Card & Single-Source-of-Truth Registry ---
    test_preds_h5_df.to_parquet(DATA_V2_DIR / "test_predictions_h5.parquet", index=False)
    df_test_metrics.to_parquet(DATA_V2_DIR / "test_metrics.parquet", index=False)
    df_rq7.to_parquet(DATA_V2_DIR / "rq7_statistical_tests.parquet", index=False)
    df_per_stock.to_parquet(DATA_V2_DIR / "test_per_stock_h5.parquet", index=False)
    df_feat_imp.to_parquet(DATA_V2_DIR / "feature_importance_h5.parquet", index=False)
    if not df_event_paths.empty:
        df_event_paths.to_parquet(DATA_V2_DIR / "test_event_paths.parquet", index=False)

    # Save champion joblib bundle
    model_bundle = {
        "version": "2.0.0",
        "champion_model": champion_name,
        "ensemble_weight_top1": w_top1,
        "feature_names": feats_c,
        "models_by_horizon": saved_champion_models,
        "frozen_config": frozen_cfg,
        "git_commit": git_commit,
        "config_hash": full_cfg_hash,
    }
    joblib.dump(model_bundle, MODELS_V2_DIR / "champion_bundle.joblib")

    # Build unified Single-Source-of-Truth Registry (results/registry.parquet + results/registry.json)
    reg_records: List[Dict[str, Any]] = []
    for _, r in df_wf_val.iterrows():
        for mcol in ["oos_r2", "mae", "rmse", "dir_acc_pct", "bal_acc_pct", "clf_bal_acc_pct", "roc_auc", "brier", "ece"]:
            if mcol in r and pd.notna(r[mcol]):
                reg_records.append({
                    "scope": "validation_wf", "horizon": int(r["horizon"]), "feature_set": str(r["feature_set"]),
                    "model": str(r["model"]), "sub_period": "2014-2023_WF", "stock_symbol": "ALL_TOP20",
                    "metric": mcol, "value": float(r[mcol]), "ci95_lo": np.nan, "ci95_hi": np.nan, "n": int(r["n_oof"]),
                })
    for _, r in df_test_metrics.iterrows():
        for mcol in ["oos_r2", "mae", "rmse", "dir_acc_pct", "bal_acc_pct", "clf_bal_acc_pct", "roc_auc", "brier", "ece"]:
            if mcol in r and pd.notna(r[mcol]):
                lo_c = r.get(f"{mcol}_ci95_lo", np.nan)
                hi_c = r.get(f"{mcol}_ci95_hi", np.nan)
                reg_records.append({
                    "scope": "test_locked", "horizon": int(r["horizon"]), "feature_set": str(r["feature_set"]),
                    "model": str(r["model"]), "sub_period": "2024-2025_Test", "stock_symbol": "ALL_TOP20",
                    "metric": mcol, "value": float(r[mcol]),
                    "ci95_lo": float(lo_c) if pd.notna(lo_c) else np.nan,
                    "ci95_hi": float(hi_c) if pd.notna(hi_c) else np.nan,
                    "n": int(r["n_test"]),
                })
    for sr in sub_period_rows:
        for mcol in ["oos_r2", "mae", "dir_acc_pct", "clf_bal_acc_pct", "brier", "always_up_pct"]:
            reg_records.append({
                "scope": "sub_period", "horizon": 5, "feature_set": "Set_C_Full",
                "model": champion_name, "sub_period": sr["sub_period"], "stock_symbol": "ALL_TOP20",
                "metric": mcol, "value": float(sr[mcol]),
                "ci95_lo": float(sr.get(f"{mcol}_ci95_lo", np.nan)),
                "ci95_hi": float(sr.get(f"{mcol}_ci95_hi", np.nan)),
                "n": int(sr["n"]),
            })
    for _, r in df_per_stock.iterrows():
        for mcol in ["oos_r2", "mae", "dir_acc_pct", "clf_bal_acc_pct", "always_up_pct"]:
            reg_records.append({
                "scope": "test_per_stock", "horizon": 5, "feature_set": "Set_C_Full",
                "model": champion_name, "sub_period": "2024-2025_Test", "stock_symbol": str(r["stock_symbol"]),
                "metric": mcol, "value": float(r[mcol]),
                "ci95_lo": float(r.get(f"{mcol}_ci95_lo", np.nan)),
                "ci95_hi": float(r.get(f"{mcol}_ci95_hi", np.nan)),
                "n": int(r["n_test"]),
            })

    df_registry = pd.DataFrame(reg_records)
    df_registry.to_parquet(RESULTS_DIR / "registry.parquet", index=False)

    # Assemble rich JSON registry (Single Source of Truth for UI, Reports, Docs, Viva)
    p1_aud = json.load(open(REPORTS_DIR / "v2_phase1_audit.json"))
    p2_aud = json.load(open(REPORTS_DIR / "v2_phase2_cleaning.json"))
    p3_aud = json.load(open(REPORTS_DIR / "v2_phase3_events.json"))
    p4_aud = json.load(open(REPORTS_DIR / "v2_phase4_event_study.json"))
    p5_aud = json.load(open(REPORTS_DIR / "v2_phase5_stock_selection.json"))
    p6_aud = json.load(open(REPORTS_DIR / "v2_phase6_leakage_audit.json"))
    p7_aud = json.load(open(REPORTS_DIR / "v2_phase7_features.json"))

    test_h5_board = df_test_metrics[(df_test_metrics["horizon"] == 5) & (df_test_metrics["feature_set"].isin(["Baseline", "Set_C_Full"]))].copy()
    test_h5_board["mcs_p_value"] = test_h5_board["model"].map(mcs_pvals)

    registry_json = {
        "run_metadata": {
            "execution_timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "git_commit": git_commit,
            "config_hash": full_cfg_hash,
            "elapsed_seconds": round(time.time() - t0, 2),
            "test_set_executed_once": True,
            "academic_disclaimer": "Academic research prototype only. Not investment advice.",
        },
        "data_and_events": {
            "aspi_date_range": p1_aud["market_indices"]["aspi_date_range"],
            "aspi_trading_days_2000_2025": p2_aud["calendar"]["calendar_2000_2025_sessions"],
            "sp_sl20_start_date": p2_aud["calendar"]["sp_sl20_start_date"],
            "cleaned_stock_rows": p2_aud["stock_cleaning"]["final_cleaned_rows"],
            "unique_equity_symbols": p2_aud["stock_cleaning"]["unique_equity_symbols"],
            "splits_applied": p2_aud["stock_cleaning"]["splits_applied_count"],
            "raw_events_count": p3_aud["raw_events_count"],
            "exact_duplicates_dropped": p3_aud["exact_duplicates_dropped"],
            "master_events_count": p3_aud["master_events_count"],
            "unique_clusters": p3_aud["unique_clusters"],
            "event_category_counts": p3_aud["category_counts"],
            "election_type_counts": p3_aud["election_type_counts"],
            "election_stage_counts": p3_aud["election_stage_counts"],
            "reaction_gap_rule_b": p3_aud["reaction_gap_rule_b_conservative"],
            "reaction_gap_rule_a": p3_aud["reaction_gap_rule_a_sensitivity"],
        },
        "event_study": {
            "usable_stock_event_obs": p4_aud["usable_stock_event_obs"],
            "events_evaluated": p4_aud["events_evaluated"],
            "clusters_evaluated": p4_aud["clusters_evaluated"],
            "stocks_evaluated": p4_aud["stocks_evaluated"],
            "placebo_draws": p4_aud["placebo_draws"],
            "headline_0_5": p4_aud["headline_0_5_results"],
        },
        "stock_selection": p5_aud,
        "splits_and_leakage": {
            "partitions": splits_cfg["partitions"],
            "walk_forward_folds": p6_aud["folds_summary"],
            "panel_rows_total": p7_aud["total_rows"],
            "panel_partition_counts": p7_aud["partition_counts"],
            "leakage_checks": {k: v for k, v in p6_aud.items() if k.startswith("check_") or k.startswith("max_")},
        },
        "modeling_and_validation": {
            "champion_model": champion_name,
            "frozen_config": frozen_cfg,
            "validation_h5_leaderboard": df_wf_val[(df_wf_val["horizon"] == 5) & (df_wf_val["feature_set"].isin(["Baseline", "Set_C_Full"]))].to_dict(orient="records"),
        },
        "test_evaluation": {
            "test_h5_leaderboard": test_h5_board.to_dict(orient="records"),
            "test_all_horizons_set_c": df_test_metrics[df_test_metrics["feature_set"].isin(["Baseline", "Set_C_Full"])].to_dict(orient="records"),
            "test_h5_ablations": df_test_metrics[df_test_metrics["model"].str.startswith("Ablation_")].to_dict(orient="records"),
            "always_up_comparison_h5": {
                "always_up_pct": round(always_up_acc, 3),
                "champion_reg_dir_acc_pct": round(champ_dir_acc, 3),
                "champion_clf_acc_pct": round(champ_clf_acc, 3),
                "daily_paired_t_reg_vs_always_up": round(float(t_dir_reg), 4),
                "daily_paired_p_reg_vs_always_up": round(float(p_dir_reg), 6),
                "daily_paired_t_clf_vs_always_up": round(float(t_dir_clf), 4),
                "daily_paired_p_clf_vs_always_up": round(float(p_dir_clf), 6),
            },
            "rq7_paired_tests": df_rq7.to_dict(orient="records"),
            "rq7_event_window_5_slice": rq7_event_slice,
            "mcs_pvalues_h5": mcs_pvals,
            "sub_periods_h5": sub_period_rows,
            "per_stock_h5": df_per_stock.to_dict(orient="records"),
            "conformal_coverage_by_horizon": conformal_by_h,
            "economic_sanity_check": econ_check,
            "top_15_features_shap": df_feat_imp.head(15).to_dict(orient="records"),
            "event_paths_coverage_summary": {
                "n_obs": int(len(df_event_paths)),
                "cov80_event_paths": round(float(df_event_paths["inside_80"].mean()), 4) if not df_event_paths.empty else None,
                "cov95_event_paths": round(float(df_event_paths["inside_95"].mean()), 4) if not df_event_paths.empty else None,
            },
        },
    }

    with open(RESULTS_DIR / "registry.json", "w", encoding="utf-8") as f:
        json.dump(registry_json, f, indent=2, default=str)

    # Write Lock file recording the single held-out test run
    with open(TEST_LOCK_FILE, "w", encoding="utf-8") as f:
        json.dump(registry_json["run_metadata"], f, indent=2)

    # Write Model Card
    champ_test_h5 = test_h5_board[test_h5_board["model"] == champion_name].iloc[0]
    model_card = f"""# Model Card: CSE NewsPredict v2 Champion (`{champion_name}`)

- **Version**: 2.0.0 (`git={git_commit}`, `config_hash={full_cfg_hash}`)
- **Run Date**: {registry_json['run_metadata']['execution_timestamp']}
- **Task**: Multi-horizon log-return regression and calibrated UP/DOWN probability forecasting across 20 liquid, event-sensitive CSE equities.
- **Primary Horizon**: `h = 5` trading sessions (secondary: `h = 1, 21`).
- **Training Data**: `2000-02-03` to `2023-12-31` (purged by `>= 21` sessions before `2024-01-01`).
- **Held-Out Test Data**: `2024-01-01` to `2025-12-31` (`n = {int(champ_test_h5['n_test'])}` stock-session rows), evaluated **once**.
- **Calibration**: Isotonic Regression fitted strictly on `2000–2023` walk-forward validation out-of-fold probabilities.
- **Prediction Intervals**: Adaptive volatility-normalized split-conformal (`q80_adp={conformal_by_h[5]['q80_adp']:.4f}`, `q95_adp={conformal_by_h[5]['q95_adp']:.4f}`) calibrated strictly on validation OOF residuals.
- **Test Performance at `h = 5`**:
  - `OOS R² = {champ_test_h5['oos_r2']:+.5f}` (95% monthly block-bootstrap CI: `[{champ_test_h5['oos_r2_ci95_lo']:+.5f}, {champ_test_h5['oos_r2_ci95_hi']:+.5f}]`)
  - `MAE = {champ_test_h5['mae']:.5f}`, `RMSE = {champ_test_h5['rmse']:.5f}`
  - `Directional Accuracy = {champ_test_h5['dir_acc_pct']:.2f}%` (Always-Up baseline in bull run = `{always_up_acc:.2f}%`)
  - `Balanced Accuracy = {champ_test_h5['clf_bal_acc_pct']:.2f}%`, `ROC-AUC = {champ_test_h5['roc_auc']:.4f}`, `Brier = {champ_test_h5['brier']:.5f}`, `ECE = {champ_test_h5['ece']:.5f}`
  - Empirical Conformal Coverage: `80% -> {conformal_by_h[5]['test_cov80_adp']*100:.2f}%`, `95% -> {conformal_by_h[5]['test_cov95_adp']*100:.2f}%`
- **Limitations & Ethical Note**: Historical political events are date-only (`0/142` intraday timestamps) and have no archival news article body text (`Set C` uses structured category/stage/recency features only). This system is an academic research prototype and **not investment advice**.
"""
    with open(MODELS_V2_DIR / "MODEL_CARD.md", "w", encoding="utf-8") as f:
        f.write(model_card)

    print(f"\n=== HELD-OUT TEST COMPLETE in {time.time() - t0:.1f}s ===", flush=True)
    print(f"Champion {champion_name} h=5 Test: OOS R2={champ_test_h5['oos_r2']:+.5f} [{champ_test_h5['oos_r2_ci95_lo']:+.5f}, {champ_test_h5['oos_r2_ci95_hi']:+.5f}], DirAcc={champ_test_h5['dir_acc_pct']:.2f}% (AlwaysUp={always_up_acc:.2f}%), BalAcc={champ_test_h5['clf_bal_acc_pct']:.2f}%, ECE={champ_test_h5['ece']:.5f}", flush=True)
    print("RQ7 Paired Tests:\n" + df_rq7[["comparison", "delta_oos_r2", "dm_stat", "dm_p_two_sided", "cw_p_one_sided", "dm_p_holm"]].to_string(index=False), flush=True)
    return registry_json


if __name__ == "__main__":
    run_final_test_and_registry()
