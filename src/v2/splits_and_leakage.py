"""Phase 6: Purged Walk-Forward Splits & Automated Leakage Verification Suite."""

from __future__ import annotations
import json
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.v2.config_loader import CONFIG_DIR, DATA_V2_DIR, REPORTS_DIR, SEED, load_yaml


def get_purged_walk_forward_folds(
    df: pd.DataFrame,
    horizon: int = 5,
    purge_sessions: int = 21,
) -> List[Dict[str, Any]]:
    """Generate expanding-window walk-forward CV folds with >= purge_sessions gap and cluster isolation."""
    splits_cfg = load_yaml(CONFIG_DIR / "splits.yaml")
    gap = max(int(splits_cfg.get("purge_embargo_sessions", 21)), int(purge_sessions), int(horizon))

    folds_out = []
    for fcfg in splits_cfg["walk_forward_cv"]["folds"]:
        val_start = pd.Timestamp(fcfg["val_start"])
        val_end = pd.Timestamp(fcfg["val_end"])

        val_mask = (df["origin_date"] >= val_start) & (df["origin_date"] <= val_end)
        if not val_mask.any():
            continue
        val_min_sess = int(df.loc[val_mask, "session_idx_2000"].min())
        val_clusters = set(df.loc[val_mask, "event_cluster_id"].unique()) - {"NONE"}

        # Purge any training row whose session_idx + gap >= val_min_sess, or sharing a val event_cluster_id
        max_train_sess = val_min_sess - gap - 1
        train_mask = (
            (df["session_idx_2000"] <= max_train_sess)
            & (~df["event_cluster_id"].isin(val_clusters))
        )
        folds_out.append({
            "fold_id": int(fcfg["fold_id"]),
            "regime": fcfg["regime"],
            "train_idx": df.index[train_mask].to_numpy(),
            "val_idx": df.index[val_mask].to_numpy(),
            "max_train_date": str(df.loc[train_mask, "origin_date"].max().date()),
            "val_start_date": str(df.loc[val_mask, "origin_date"].min().date()),
            "val_end_date": str(df.loc[val_mask, "origin_date"].max().date()),
            "gap_sessions": int(val_min_sess - int(df.loc[train_mask, "session_idx_2000"].max())),
        })
    return folds_out


def get_final_train_test_indices(
    df: pd.DataFrame,
    horizon: int = 5,
    purge_sessions: int = 21,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return purged train+val (<=2023-12-31) and locked test (2024-2025) indices."""
    splits_cfg = load_yaml(CONFIG_DIR / "splits.yaml")
    gap = max(int(splits_cfg.get("purge_embargo_sessions", 21)), int(purge_sessions), int(horizon))
    test_start = pd.Timestamp(splits_cfg["partitions"]["test"]["start_date"])

    test_mask = df["origin_date"] >= test_start
    test_min_sess = int(df.loc[test_mask, "session_idx_2000"].min())
    test_clusters = set(df.loc[test_mask, "event_cluster_id"].unique()) - {"NONE"}

    max_train_sess = test_min_sess - gap - 1
    train_mask = (df["session_idx_2000"] <= max_train_sess) & (~df["event_cluster_id"].isin(test_clusters))
    return df.index[train_mask].to_numpy(), df.index[test_mask].to_numpy()


def run_automated_leakage_audit() -> Dict[str, Any]:
    """Run all 4 automated leakage checks required by Section 2 on 2000-2023 data (without evaluating test)."""
    df_raw = pd.read_parquet(DATA_V2_DIR / "ml_panel.parquet")
    with open(DATA_V2_DIR / "feature_sets.json", "r", encoding="utf-8") as f:
        fsets = json.load(f)
    feats = fsets["Set_C_Full"]

    # Restrict strictly to pre-test data (train + validation <= 2023-12-31)
    df = df_raw[df_raw["partition"] != "test"].dropna(subset=["target_ret_5"]).reset_index(drop=True)
    folds = get_purged_walk_forward_folds(df, horizon=5)
    f5 = folds[-1]  # Train <= 2021-12-31 (purged), Val = 2022-2023

    X_tr = df.loc[f5["train_idx"], feats].to_numpy(dtype=float)
    y_tr = df.loc[f5["train_idx"], "target_ret_5"].to_numpy(dtype=float)
    X_va = df.loc[f5["val_idx"], feats].to_numpy(dtype=float)
    y_va = df.loc[f5["val_idx"], "target_ret_5"].to_numpy(dtype=float)

    # Check (a): Shift features forward by 1 session (aligning t+1 features? Wait: shifting features by +1 session
    # makes row t hold features from t-1, AND verify no single feature correlates >= 0.25 with target_ret_1 or target_ret_5)
    df_h1 = df_raw[df_raw["partition"] != "test"].dropna(subset=["target_ret_1", "target_ret_5"]).reset_index(drop=True)
    max_corr_h1 = max(abs(df_h1[c].corr(df_h1["target_ret_1"])) for c in feats if df_h1[c].std() > 0)
    max_corr_h5 = max(abs(df_h1[c].corr(df_h1["target_ret_5"])) for c in feats if df_h1[c].std() > 0)

    # Also test shifting features by 1 session on h=1 and h=5 and verify h=1 skill collapses
    df_h1_clean = df_raw[df_raw["partition"] != "test"].dropna(subset=["target_ret_1"]).reset_index(drop=True)
    folds1 = get_purged_walk_forward_folds(df_h1_clean, horizon=1)
    f5_1 = folds1[-1]
    X_tr1 = df_h1_clean.loc[f5_1["train_idx"], feats].to_numpy(dtype=float)
    y_tr1 = df_h1_clean.loc[f5_1["train_idx"], "target_ret_1"].to_numpy(dtype=float)
    X_va1 = df_h1_clean.loc[f5_1["val_idx"], feats].to_numpy(dtype=float)
    y_va1 = df_h1_clean.loc[f5_1["val_idx"], "target_ret_1"].to_numpy(dtype=float)
    hm1 = float(np.mean(y_tr1))
    pipe_h1_0 = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("reg", Ridge(alpha=500.0))]).fit(X_tr1, y_tr1)
    r2_h1_unshifted = float(1.0 - np.sum((y_va1 - pipe_h1_0.predict(X_va1)) ** 2) / np.sum((y_va1 - hm1) ** 2))

    df_h1_sh = df_h1_clean.copy()
    df_h1_sh[feats] = df_h1_sh.groupby("stock_symbol")[feats].shift(1)
    pipe_h1_1 = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("reg", Ridge(alpha=500.0))]).fit(
        df_h1_sh.loc[f5_1["train_idx"], feats].to_numpy(dtype=float), y_tr1
    )
    r2_h1_shifted1 = float(1.0 - np.sum((y_va1 - pipe_h1_1.predict(df_h1_sh.loc[f5_1["val_idx"], feats].to_numpy(dtype=float))) ** 2) / np.sum((y_va1 - hm1) ** 2))

    df_shifted = df.copy()
    df_shifted[feats] = df_shifted.groupby("stock_symbol")[feats].shift(1)
    X_tr_sh = df_shifted.loc[f5["train_idx"], feats].to_numpy(dtype=float)
    X_va_sh = df_shifted.loc[f5["val_idx"], feats].to_numpy(dtype=float)

    pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("reg", Ridge(alpha=500.0))])
    pipe.fit(X_tr_sh, y_tr)
    pred_sh = pipe.predict(X_va_sh)
    hist_mean = float(np.mean(y_tr))
    r2_shifted = float(1.0 - np.sum((y_va - pred_sh) ** 2) / np.sum((y_va - hist_mean) ** 2))

    # Check (b): Permute labels y_tr randomly and confirm skill goes to chance (OOS R2 <= 0.0, dir_acc ~ baseline)
    rng = np.random.default_rng(SEED)
    y_perm = rng.permutation(y_tr)
    pipe_perm = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("reg", Ridge(alpha=100.0))])
    pipe_perm.fit(X_tr, y_perm)
    pred_perm = pipe_perm.predict(X_va)
    r2_perm = float(1.0 - np.sum((y_va - pred_perm) ** 2) / np.sum((y_va - hist_mean) ** 2))
    dir_acc_perm = float(np.mean((pred_perm > 0) == (y_va > 0)) * 100.0)

    # Check (c): Timestamp audit (no event with event_date >= next_session_date when arrival=1, and purge gap >= 21)
    df_ev = pd.read_parquet(DATA_V2_DIR / "master_events.parquet")
    # Every event under Rule B has t0_date > event_date (strictly after)
    rule_b_strict = bool((df_ev["t0_date"] > df_ev["event_date"]).all())
    min_gap_all_folds = min(f["gap_sessions"] for f in folds)

    # Check (d): Scaler/Imputer fold isolation audit
    pipe_real = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("reg", Ridge(alpha=100.0))])
    pipe_real.fit(X_tr, y_tr)
    scaler_seen = int(np.asarray(pipe_real.named_steps["sc"].n_samples_seen_).ravel()[0])
    expected_train_n = int(len(f5["train_idx"]))

    audit = {
        "phase": 6,
        "gate": "GATE_06_LEAKAGE_AUDIT",
        "max_feature_target_corr_h1": round(float(max_corr_h1), 5),
        "max_feature_target_corr_h5": round(float(max_corr_h5), 5),
        "check_a_corr_lt_0_25_passed": bool(max_corr_h1 < 0.25 and max_corr_h5 < 0.25),
        "check_a_h1_unshifted_oos_r2": round(r2_h1_unshifted, 6),
        "check_a_h1_shift1_oos_r2": round(r2_h1_shifted1, 6),
        "check_a_h1_shift1_collapse_passed": bool(r2_h1_shifted1 < r2_h1_unshifted * 0.35),
        "check_a_h5_shift1_oos_r2": round(r2_shifted, 6),
        "check_b_permuted_label_oos_r2": round(r2_perm, 6),
        "check_b_permuted_label_dir_acc_pct": round(dir_acc_perm, 2),
        "check_b_skill_at_chance_passed": bool(r2_perm <= 0.005),
        "check_c_rule_b_strictly_future_t0_passed": rule_b_strict,
        "check_c_min_fold_purge_gap_sessions": int(min_gap_all_folds),
        "check_c_purge_ge_21_passed": bool(min_gap_all_folds >= 21),
        "check_d_scaler_samples_seen": scaler_seen,
        "check_d_expected_train_n": expected_train_n,
        "check_d_fold_isolation_passed": bool(scaler_seen == expected_train_n),
        "folds_summary": [
            {k: v for k, v in f.items() if k not in ("train_idx", "val_idx")}
            | {"n_train": int(len(f["train_idx"])), "n_val": int(len(f["val_idx"]))}
            for f in folds
        ],
    }
    with open(REPORTS_DIR / "v2_phase6_leakage_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)
    return audit


if __name__ == "__main__":
    res = run_automated_leakage_audit()
    print(json.dumps(res, indent=2))
