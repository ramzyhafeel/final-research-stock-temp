"""Phase 8 & 9: Walk-Forward Validation Baselines, Optuna Tuning, Calibration, and Split-Conformal Intervals.
Strictly uses 2000-2023 walk-forward folds; NEVER touches the locked 2024-2025 test set.
"""

from __future__ import annotations
import json
import time
import warnings
from typing import Any, Dict, List, Tuple
import joblib
import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor, HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import ElasticNet, LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, balanced_accuracy_score, brier_score_loss, f1_score, mean_absolute_error, roc_auc_score, root_mean_squared_error
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

from src.v2.config_loader import CONFIG_DIR, DATA_V2_DIR, MODELS_V2_DIR, REPORTS_DIR, SEED, load_yaml
from src.v2.splits_and_leakage import get_purged_walk_forward_folds

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore")

HORIZONS = [1, 5, 21]
NUM_THREADS = 12


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return np.nan
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1] if i < n_bins - 1 else y_prob <= bins[i + 1])
        if mask.any():
            acc = float(np.mean(y_true[mask]))
            conf = float(np.mean(y_prob[mask]))
            ece += (mask.sum() / n) * abs(acc - conf)
    return float(ece)


def eval_regression_and_direction(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    hist_mean_bench: np.ndarray,
) -> Dict[str, float]:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))
    sse_model = float(np.sum((y_true - y_pred) ** 2))
    sse_bench = float(np.sum((y_true - hist_mean_bench) ** 2))
    oos_r2 = 1.0 - (sse_model / sse_bench) if sse_bench > 1e-12 else 0.0
    y_dir_true = (y_true > 0.0).astype(int)
    y_dir_pred = (y_pred > 0.0).astype(int)
    dir_acc = float(accuracy_score(y_dir_true, y_dir_pred) * 100.0)
    bal_acc = float(balanced_accuracy_score(y_dir_true, y_dir_pred) * 100.0)
    return {
        "mae": round(mae, 6),
        "rmse": round(rmse, 6),
        "oos_r2": round(oos_r2, 6),
        "dir_acc_pct": round(dir_acc, 3),
        "bal_acc_pct": round(bal_acc, 3),
    }


def eval_classification(y_true_bin: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    y_prob = np.clip(y_prob, 1e-6, 1.0 - 1e-6)
    y_pred = (y_prob >= threshold).astype(int)
    acc = float(accuracy_score(y_true_bin, y_pred) * 100.0)
    bal_acc = float(balanced_accuracy_score(y_true_bin, y_pred) * 100.0)
    macro_f1 = float(f1_score(y_true_bin, y_pred, average="macro", zero_division=0))
    brier = float(brier_score_loss(y_true_bin, y_prob))
    ece = compute_ece(y_true_bin, y_prob)
    try:
        auc = float(roc_auc_score(y_true_bin, y_prob)) if len(np.unique(y_true_bin)) > 1 else 0.5
    except Exception:
        auc = 0.5
    return {
        "clf_acc_pct": round(acc, 3),
        "clf_bal_acc_pct": round(bal_acc, 3),
        "macro_f1": round(macro_f1, 4),
        "roc_auc": round(auc, 4),
        "brier": round(brier, 5),
        "ece": round(ece, 5),
    }


def _check_leakage_alarm(model_name: str, h: int, oos_r2: float, dir_acc: float) -> None:
    if h == 5 and (dir_acc > 65.0 or oos_r2 > 0.15):
        raise RuntimeError(
            f"LEAKAGE ALARM TRIGGERED! Model={model_name}, h={h}: dir_acc={dir_acc:.2f}%, oos_r2={oos_r2:.4f}"
        )


def _fit_predict_regressor(model_family: str, params: Dict[str, Any], X_tr, y_tr, X_va) -> np.ndarray:
    if model_family == "Ridge":
        pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("m", Ridge(**params))])
        return pipe.fit(X_tr, y_tr).predict(X_va)
    if model_family == "ElasticNet":
        pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("m", ElasticNet(**params, random_state=SEED, max_iter=2000))])
        return pipe.fit(X_tr, y_tr).predict(X_va)
    if model_family == "MLP":
        pipe = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("m", MLPRegressor(hidden_layer_sizes=(64, 32), alpha=0.05, early_stopping=True, max_iter=60, random_state=SEED)),
        ])
        return pipe.fit(X_tr, y_tr).predict(X_va)
    if model_family == "RandomForest":
        pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("m", RandomForestRegressor(**params, bootstrap=True, max_samples=0.6, random_state=SEED, n_jobs=NUM_THREADS))])
        return pipe.fit(X_tr, y_tr).predict(X_va)
    if model_family == "ExtraTrees":
        pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("m", ExtraTreesRegressor(**params, bootstrap=True, max_samples=0.6, random_state=SEED, n_jobs=NUM_THREADS))])
        return pipe.fit(X_tr, y_tr).predict(X_va)
    if model_family == "HistGB":
        m = HistGradientBoostingRegressor(**params, random_state=SEED)
        return m.fit(X_tr, y_tr).predict(X_va)
    if model_family == "XGBoost":
        m = xgb.XGBRegressor(**params, tree_method="hist", device="cpu", n_jobs=NUM_THREADS, random_state=SEED, verbosity=0)
        return m.fit(X_tr, y_tr).predict(X_va)
    if model_family == "LightGBM":
        m = LGBMRegressor(**params, n_jobs=NUM_THREADS, random_state=SEED, verbose=-1)
        return m.fit(X_tr, y_tr).predict(X_va)
    if model_family == "CatBoost":
        m = CatBoostRegressor(**params, thread_count=NUM_THREADS, random_seed=SEED, verbose=0)
        return m.fit(X_tr, y_tr).predict(X_va)
    raise ValueError(model_family)


def _fit_predict_classifier(model_family: str, params: Dict[str, Any], X_tr, y_tr, X_va) -> np.ndarray:
    if model_family == "LogisticRegression":
        pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("m", LogisticRegression(**params, max_iter=1000, random_state=SEED))])
        return pipe.fit(X_tr, y_tr).predict_proba(X_va)[:, 1]
    if model_family == "MLP":
        pipe = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("m", MLPClassifier(hidden_layer_sizes=(64, 32), alpha=0.05, early_stopping=True, max_iter=60, random_state=SEED)),
        ])
        return pipe.fit(X_tr, y_tr).predict_proba(X_va)[:, 1]
    if model_family == "RandomForest":
        pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("m", RandomForestClassifier(**params, bootstrap=True, max_samples=0.6, random_state=SEED, n_jobs=NUM_THREADS))])
        return pipe.fit(X_tr, y_tr).predict_proba(X_va)[:, 1]
    if model_family == "ExtraTrees":
        pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("m", ExtraTreesClassifier(**params, bootstrap=True, max_samples=0.6, random_state=SEED, n_jobs=NUM_THREADS))])
        return pipe.fit(X_tr, y_tr).predict_proba(X_va)[:, 1]
    if model_family == "HistGB":
        m = HistGradientBoostingClassifier(**params, random_state=SEED)
        return m.fit(X_tr, y_tr).predict_proba(X_va)[:, 1]
    if model_family == "XGBoost":
        m = xgb.XGBClassifier(**params, tree_method="hist", device="cpu", n_jobs=NUM_THREADS, random_state=SEED, verbosity=0, eval_metric="logloss")
        return m.fit(X_tr, y_tr).predict_proba(X_va)[:, 1]
    if model_family == "LightGBM":
        m = LGBMClassifier(**params, n_jobs=NUM_THREADS, random_state=SEED, verbose=-1)
        return m.fit(X_tr, y_tr).predict_proba(X_va)[:, 1]
    if model_family == "CatBoost":
        m = CatBoostClassifier(**params, thread_count=NUM_THREADS, random_seed=SEED, verbose=0)
        return m.fit(X_tr, y_tr).predict_proba(X_va)[:, 1]
    raise ValueError(model_family)


def run_walk_forward_validation_v2() -> Dict[str, Any]:
    t0 = time.time()
    df_raw = pd.read_parquet(DATA_V2_DIR / "ml_panel.parquet")
    with open(DATA_V2_DIR / "feature_sets.json", "r", encoding="utf-8") as f:
        fsets = json.load(f)
    selection_cfg = load_yaml(CONFIG_DIR / "selection.yaml")

    # Strictly pre-test data only (<= 2023-12-31)
    df_pre = df_raw[df_raw["partition"] != "test"].copy()
    feats_c = fsets["Set_C_Full"]

    # --- Step 1: Optuna Hyperparameter Tuning on h=5 Walk-Forward CV (10 trials per family, logged) ---
    print("Phase 8.1: Optuna Walk-Forward Hyperparameter Tuning at Primary Horizon h=5 (Set C)...")
    df_h5 = df_pre.dropna(subset=["target_ret_5", "target_up_5"]).reset_index(drop=True)
    folds_h5 = get_purged_walk_forward_folds(df_h5, horizon=5)

    optuna_trial_logs: List[Dict[str, Any]] = []
    best_params_by_family: Dict[str, Dict[str, Any]] = {}

    # Pre-cache numpy arrays for h=5 folds once so Optuna trials incur zero DataFrame slicing overhead
    cached_folds_h5 = [
        (
            df_h5.loc[fobj["train_idx"], feats_c].to_numpy(float),
            df_h5.loc[fobj["train_idx"], "target_ret_5"].to_numpy(float),
            df_h5.loc[fobj["val_idx"], feats_c].to_numpy(float),
            df_h5.loc[fobj["val_idx"], "target_ret_5"].to_numpy(float),
            float(df_h5.loc[fobj["train_idx"], "target_ret_5"].mean()),
        )
        for fobj in folds_h5
    ]

    def _eval_wf_h5(family: str, params: Dict[str, Any]) -> Tuple[float, float, float]:
        preds_all, trues_all, hm_all = [], [], []
        for X_tr, y_tr, X_va, y_va, hm_val in cached_folds_h5:
            p_va = _fit_predict_regressor(family, params, X_tr, y_tr, X_va)
            preds_all.append(p_va)
            trues_all.append(y_va)
            hm_all.append(np.full(len(y_va), hm_val))
        yp = np.concatenate(preds_all)
        yt = np.concatenate(trues_all)
        yb = np.concatenate(hm_all)
        m = eval_regression_and_direction(yt, yp, yb)
        _check_leakage_alarm(family, 5, m["oos_r2"], m["dir_acc_pct"])
        return m["oos_r2"], m["mae"], m["dir_acc_pct"]

    search_spaces = {
        "Ridge": lambda tr: {"alpha": tr.suggest_float("alpha", 50.0, 10000.0, log=True)},
        "RandomForest": lambda tr: {
            "n_estimators": 80,
            "max_depth": tr.suggest_int("max_depth", 4, 8),
            "min_samples_leaf": tr.suggest_int("min_samples_leaf", 40, 160),
            "max_features": tr.suggest_float("max_features", 0.2, 0.5),
        },
        "ExtraTrees": lambda tr: {
            "n_estimators": 80,
            "max_depth": tr.suggest_int("max_depth", 4, 8),
            "min_samples_leaf": tr.suggest_int("min_samples_leaf", 40, 160),
            "max_features": tr.suggest_float("max_features", 0.2, 0.5),
        },
        "HistGB": lambda tr: {
            "max_iter": tr.suggest_int("max_iter", 60, 200),
            "max_depth": tr.suggest_int("max_depth", 3, 6),
            "learning_rate": tr.suggest_float("learning_rate", 0.01, 0.08, log=True),
            "min_samples_leaf": tr.suggest_int("min_samples_leaf", 30, 200),
            "l2_regularization": tr.suggest_float("l2_regularization", 1.0, 50.0, log=True),
        },
        "XGBoost": lambda tr: {
            "n_estimators": tr.suggest_int("n_estimators", 60, 220),
            "max_depth": tr.suggest_int("max_depth", 2, 5),
            "learning_rate": tr.suggest_float("learning_rate", 0.01, 0.08, log=True),
            "subsample": tr.suggest_float("subsample", 0.6, 0.9),
            "colsample_bytree": tr.suggest_float("colsample_bytree", 0.4, 0.9),
            "reg_lambda": tr.suggest_float("reg_lambda", 5.0, 100.0, log=True),
            "min_child_weight": tr.suggest_int("min_child_weight", 20, 150),
        },
        "LightGBM": lambda tr: {
            "n_estimators": tr.suggest_int("n_estimators", 60, 220),
            "num_leaves": tr.suggest_int("num_leaves", 7, 31),
            "max_depth": tr.suggest_int("max_depth", 3, 6),
            "learning_rate": tr.suggest_float("learning_rate", 0.01, 0.08, log=True),
            "subsample": tr.suggest_float("subsample", 0.6, 0.9),
            "colsample_bytree": tr.suggest_float("colsample_bytree", 0.4, 0.9),
            "reg_lambda": tr.suggest_float("reg_lambda", 5.0, 100.0, log=True),
            "min_child_samples": tr.suggest_int("min_child_samples", 30, 200),
        },
        "CatBoost": lambda tr: {
            "iterations": tr.suggest_int("iterations", 80, 200),
            "depth": tr.suggest_int("depth", 3, 6),
            "learning_rate": tr.suggest_float("learning_rate", 0.015, 0.08, log=True),
            "l2_leaf_reg": tr.suggest_float("l2_leaf_reg", 5.0, 80.0, log=True),
            "border_count": 64,
        },
    }

    ckpt_dir = MODELS_V2_DIR / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    N_TRIALS = 6
    for fam, space_fn in search_spaces.items():
        ckpt_file = ckpt_dir / f"optuna_{fam}.json"
        if ckpt_file.exists():
            with open(ckpt_file, "r", encoding="utf-8") as cf:
                c_data = json.load(cf)
            best_params_by_family[fam] = c_data["best_params"]
            optuna_trial_logs.extend(c_data["trials"])
            print(f"  {fam:14s}: loaded checkpoint (best WF OOS R2={c_data['best_value']:+.5f})", flush=True)
            continue
        tfam = time.time()
        fam_trials: List[Dict[str, Any]] = []
        sampler = optuna.samplers.TPESampler(seed=SEED)
        study = optuna.create_study(direction="maximize", sampler=sampler)

        def objective(trial):
            p = space_fn(trial)
            r2, mae, da = _eval_wf_h5(fam, p)
            trec = {
                "family": fam, "trial_number": trial.number,
                "wf_oos_r2": r2, "wf_mae": mae, "wf_dir_acc_pct": da,
                "params_json": json.dumps(p),
            }
            fam_trials.append(trec)
            optuna_trial_logs.append(trec)
            return r2

        study.optimize(objective, n_trials=N_TRIALS)
        best_p = space_fn(study.best_trial)
        best_params_by_family[fam] = best_p
        with open(ckpt_file, "w", encoding="utf-8") as cf:
            json.dump({"best_params": best_p, "best_value": float(study.best_value), "trials": fam_trials}, cf, indent=2)
        print(f"  {fam:14s}: best WF OOS R2={study.best_value:+.5f} in {time.time() - tfam:.1f}s", flush=True)

    pd.DataFrame(optuna_trial_logs).to_csv(REPORTS_DIR / "v2_optuna_trials.csv", index=False)

    # --- Step 2: Full Walk-Forward Evaluation Across Horizons (1, 5, 21) & Feature Sets ---
    print("\nPhase 8.2: Evaluating Baselines, Tuned Models, MLP, and Ablations on 5 Walk-Forward Folds...")
    wf_results: List[Dict[str, Any]] = []
    oof_store_h5: Dict[str, np.ndarray] = {}
    oof_clf_store_h5: Dict[str, np.ndarray] = {}
    oof_meta_h5: pd.DataFrame | None = None

    for h in HORIZONS:
        th = time.time()
        print(f"  Evaluating Horizon h={h}...", flush=True)
        t_col = f"target_ret_{h}"
        u_col = f"target_up_{h}"
        df_h = df_pre.dropna(subset=[t_col, u_col]).reset_index(drop=True)
        folds = get_purged_walk_forward_folds(df_h, horizon=h)

        # Collect concatenated OOF arrays across all 5 folds
        val_indices_all = np.concatenate([f["val_idx"] for f in folds])
        y_true_all = df_h.loc[val_indices_all, t_col].to_numpy(float)
        y_up_all = df_h.loc[val_indices_all, u_col].to_numpy(int)
        hm_bench_all = np.concatenate([
            np.full(len(f["val_idx"]), float(df_h.loc[f["train_idx"], t_col].mean()))
            for f in folds
        ])

        if h == 5:
            oof_meta_h5 = df_h.loc[val_indices_all, [
                "origin_date", "origin_date_str", "session_idx_2000", "stock_symbol",
                "vol_20", "in_event_window_5", "is_event_arrival", "active_event_category",
                "event_cluster_id", "partition",
            ]].copy()
            oof_meta_h5["y_true"] = y_true_all
            oof_meta_h5["y_up"] = y_up_all
            oof_meta_h5["hist_mean_bench"] = hm_bench_all

        # Baselines
        # 1. Zero Return
        b_zero = np.zeros(len(y_true_all))
        m_zero = eval_regression_and_direction(y_true_all, b_zero, hm_bench_all)
        m_zero.update(eval_classification(y_up_all, np.full(len(y_up_all), 0.5)))
        wf_results.append({"horizon": h, "feature_set": "Baseline", "model": "Baseline_Zero_Return", "hardware": "CPU", **m_zero, "n_oof": len(y_true_all)})

        # 2. Expanding Historical Mean
        b_hm = hm_bench_all
        p_hm = np.concatenate([np.full(len(f["val_idx"]), float(df_h.loc[f["train_idx"], u_col].mean())) for f in folds])
        m_hm = eval_regression_and_direction(y_true_all, b_hm, hm_bench_all)
        m_hm.update(eval_classification(y_up_all, p_hm))
        wf_results.append({"horizon": h, "feature_set": "Baseline", "model": "Baseline_Expanding_Mean", "hardware": "CPU", **m_hm, "n_oof": len(y_true_all)})

        # 3. Always Up
        m_up = eval_regression_and_direction(y_true_all, np.full(len(y_true_all), 1e-6), hm_bench_all)
        m_up["oos_r2"] = np.nan  # classification-only directional baseline
        m_up.update(eval_classification(y_up_all, np.full(len(y_up_all), 0.51)))
        wf_results.append({"horizon": h, "feature_set": "Baseline", "model": "Baseline_Always_Up", "hardware": "CPU", **m_up, "n_oof": len(y_true_all)})

        # 4. Drift-Adjusted Trailing 252-Session Mean (per stock within training fold)
        b_drift_parts = []
        for f in folds:
            tr_sub = df_h.loc[f["train_idx"]].sort_values("session_idx_2000")
            max_sess = tr_sub["session_idx_2000"].max()
            recent = tr_sub[tr_sub["session_idx_2000"] >= max_sess - 252].groupby("stock_symbol")[t_col].mean().to_dict()
            gmean = float(tr_sub[t_col].mean())
            b_drift_parts.append(df_h.loc[f["val_idx"], "stock_symbol"].map(recent).fillna(gmean).to_numpy(float))
        b_drift = np.concatenate(b_drift_parts)
        m_drift = eval_regression_and_direction(y_true_all, b_drift, hm_bench_all)
        m_drift.update(eval_classification(y_up_all, np.where(b_drift > 0, 0.55, 0.45)))
        wf_results.append({"horizon": h, "feature_set": "Baseline", "model": "Baseline_Drift_252d", "hardware": "CPU", **m_drift, "n_oof": len(y_true_all)})

        # 5. Last Return (Momentum): ret_lag{h}
        lag_col = f"ret_lag{h}" if f"ret_lag{h}" in df_h.columns else "ret_lag20"
        b_mom = df_h.loc[val_indices_all, lag_col].fillna(0.0).to_numpy(float)
        m_mom = eval_regression_and_direction(y_true_all, b_mom, hm_bench_all)
        m_mom.update(eval_classification(y_up_all, np.where(b_mom > 0, 0.55, 0.45)))
        wf_results.append({"horizon": h, "feature_set": "Baseline", "model": "Baseline_Momentum_LastRet", "hardware": "CPU", **m_mom, "n_oof": len(y_true_all)})

        # 6. Event-Category Mean
        b_ecat_parts = []
        for f in folds:
            tr_sub = df_h.loc[f["train_idx"]]
            cat_means = tr_sub.groupby("active_event_category")[t_col].mean().to_dict()
            gmean = float(tr_sub[t_col].mean())
            b_ecat_parts.append(df_h.loc[f["val_idx"], "active_event_category"].map(cat_means).fillna(gmean).to_numpy(float))
        b_ecat = np.concatenate(b_ecat_parts)
        m_ecat = eval_regression_and_direction(y_true_all, b_ecat, hm_bench_all)
        m_ecat.update(eval_classification(y_up_all, np.where(b_ecat > 0, 0.52, 0.48)))
        wf_results.append({"horizon": h, "feature_set": "Baseline", "model": "Baseline_Event_Category_Mean", "hardware": "CPU", **m_ecat, "n_oof": len(y_true_all)})

        # Models on Set C (Full)
        model_specs = [
            ("Ridge", best_params_by_family["Ridge"], None),
            ("ElasticNet", {"alpha": 0.0005, "l1_ratio": 0.3}, None),
            ("LogisticRegression", {"C": 0.05}, "LogisticRegression"),
            ("RandomForest", best_params_by_family["RandomForest"], "RandomForest"),
            ("ExtraTrees", best_params_by_family["ExtraTrees"], "ExtraTrees"),
            ("HistGB", best_params_by_family["HistGB"], "HistGB"),
            ("XGBoost", best_params_by_family["XGBoost"], "XGBoost"),
            ("LightGBM", best_params_by_family["LightGBM"], "LightGBM"),
            ("CatBoost", best_params_by_family["CatBoost"], "CatBoost"),
            ("MLP_Bounded_DL", {}, "MLP"),
        ]

        for mname, rparams, cname in model_specs:
            # Skip pure classifier on regression loop
            if mname == "LogisticRegression":
                c_preds = []
                for f in folds:
                    X_tr = df_h.loc[f["train_idx"], feats_c].to_numpy(float)
                    y_tr_c = df_h.loc[f["train_idx"], u_col].to_numpy(int)
                    X_va = df_h.loc[f["val_idx"], feats_c].to_numpy(float)
                    c_preds.append(_fit_predict_classifier("LogisticRegression", rparams, X_tr, y_tr_c, X_va))
                cp = np.concatenate(c_preds)
                cm = eval_classification(y_up_all, cp)
                wf_results.append({"horizon": h, "feature_set": "Set_C_Full", "model": "LogisticRegression", "hardware": "CPU", "mae": np.nan, "rmse": np.nan, "oos_r2": np.nan, "dir_acc_pct": cm["clf_acc_pct"], "bal_acc_pct": cm["clf_bal_acc_pct"], **cm, "n_oof": len(y_true_all)})
                if h == 5:
                    oof_clf_store_h5["LogisticRegression"] = cp
                continue

            fam_key = "MLP" if mname == "MLP_Bounded_DL" else mname
            r_preds, c_preds = [], []
            for f in folds:
                X_tr = df_h.loc[f["train_idx"], feats_c].to_numpy(float)
                y_tr = df_h.loc[f["train_idx"], t_col].to_numpy(float)
                y_tr_c = df_h.loc[f["train_idx"], u_col].to_numpy(int)
                X_va = df_h.loc[f["val_idx"], feats_c].to_numpy(float)
                r_preds.append(_fit_predict_regressor(fam_key, rparams, X_tr, y_tr, X_va))
                if cname is not None:
                    c_preds.append(_fit_predict_classifier(cname, rparams, X_tr, y_tr_c, X_va))

            rp = np.concatenate(r_preds)
            rm = eval_regression_and_direction(y_true_all, rp, hm_bench_all)
            _check_leakage_alarm(mname, h, rm["oos_r2"], rm["dir_acc_pct"])

            if cname is not None:
                cp = np.concatenate(c_preds)
                cm = eval_classification(y_up_all, cp)
            else:
                cp = np.where(rp > 0, 0.55, 0.45)
                cm = eval_classification(y_up_all, cp)

            wf_results.append({"horizon": h, "feature_set": "Set_C_Full", "model": mname, "hardware": "CPU", **rm, **cm, "n_oof": len(y_true_all)})
            if h == 5:
                oof_store_h5[mname] = rp
                if cname is not None:
                    oof_clf_store_h5[mname] = cp

        # --- Ablations across ALL 6 Feature Sets at every horizon using Ridge & LightGBM ---
        for fs_name, fs_cols in fsets.items():
            for ab_fam, ab_params in [("Ridge", best_params_by_family["Ridge"]), ("LightGBM", best_params_by_family["LightGBM"])]:
                r_preds = []
                c_preds = []
                for f in folds:
                    X_tr = df_h.loc[f["train_idx"], fs_cols].to_numpy(float)
                    y_tr = df_h.loc[f["train_idx"], t_col].to_numpy(float)
                    y_tr_c = df_h.loc[f["train_idx"], u_col].to_numpy(int)
                    X_va = df_h.loc[f["val_idx"], fs_cols].to_numpy(float)
                    r_preds.append(_fit_predict_regressor(ab_fam, ab_params, X_tr, y_tr, X_va))
                    c_preds.append(_fit_predict_classifier("LogisticRegression" if ab_fam == "Ridge" else ab_fam, {"C": 0.05} if ab_fam == "Ridge" else ab_params, X_tr, y_tr_c, X_va))
                rp = np.concatenate(r_preds)
                cp = np.concatenate(c_preds)
                rm = eval_regression_and_direction(y_true_all, rp, hm_bench_all)
                cm = eval_classification(y_up_all, cp)
                _check_leakage_alarm(f"{ab_fam}_{fs_name}", h, rm["oos_r2"], rm["dir_acc_pct"])
                wf_results.append({
                    "horizon": h, "feature_set": fs_name, "model": f"{ab_fam}_{fs_name}", "hardware": "CPU",
                    **rm, **cm, "n_oof": len(y_true_all),
                })
                if h == 5 and ab_fam == "LightGBM":
                    oof_store_h5[f"Ablation_LGBM_{fs_name}"] = rp
                if h == 5 and ab_fam == "Ridge":
                    oof_store_h5[f"Ablation_Ridge_{fs_name}"] = rp

    df_wf = pd.DataFrame(wf_results)

    # --- Step 3: Select Champion & Simple Validation-Weighted Ensemble at Primary Horizon h=5 ---
    h5_setc = df_wf[(df_wf["horizon"] == 5) & (df_wf["feature_set"] == "Set_C_Full") & (df_wf["oos_r2"].notna())].sort_values("oos_r2", ascending=False)
    print("\nWalk-Forward h=5 Set C Leaderboard:")
    print(h5_setc[["model", "oos_r2", "mae", "dir_acc_pct", "clf_bal_acc_pct", "brier", "ece"]].to_string(index=False))

    # Top-2 models (excluding bounded MLP if trees beat it)
    tree_and_lin = h5_setc[h5_setc["model"] != "MLP_Bounded_DL"]
    top1_name = str(tree_and_lin.iloc[0]["model"])
    top2_name = str(tree_and_lin.iloc[1]["model"])

    # Simple validation grid search for ensemble weight w in [0.0..1.0]
    y5_true = oof_meta_h5["y_true"].to_numpy(float)
    y5_bench = oof_meta_h5["hist_mean_bench"].to_numpy(float)
    p1 = oof_store_h5[top1_name]
    p2 = oof_store_h5[top2_name]
    best_w, best_ens_r2 = 1.0, -999.0
    for w in np.linspace(0.0, 1.0, 21):
        pe = w * p1 + (1.0 - w) * p2
        r2_e = eval_regression_and_direction(y5_true, pe, y5_bench)["oos_r2"]
        if r2_e > best_ens_r2:
            best_ens_r2 = r2_e
            best_w = float(w)
    p_ens = best_w * p1 + (1.0 - best_w) * p2
    ens_metrics = eval_regression_and_direction(y5_true, p_ens, y5_bench)
    ens_c1 = oof_clf_store_h5.get(top1_name, np.where(p1 > 0, 0.55, 0.45))
    ens_c2 = oof_clf_store_h5.get(top2_name, np.where(p2 > 0, 0.55, 0.45))
    cp_ens = best_w * ens_c1 + (1.0 - best_w) * ens_c2
    ens_clf_m = eval_classification(oof_meta_h5["y_up"].to_numpy(int), cp_ens)
    wf_results.append({
        "horizon": 5, "feature_set": "Set_C_Full",
        "model": f"Ensemble_{top1_name}_{top2_name}", "hardware": "CPU",
        **ens_metrics, **ens_clf_m, "n_oof": len(y5_true),
    })
    oof_store_h5["Ensemble_Top2"] = p_ens
    oof_clf_store_h5["Ensemble_Top2"] = cp_ens

    # Pick overall champion on h=5 OOS R2 (either best single model or Ensemble if strictly better)
    df_wf = pd.DataFrame(wf_results)
    h5_all_c = df_wf[(df_wf["horizon"] == 5) & (df_wf["feature_set"] == "Set_C_Full") & (df_wf["oos_r2"].notna()) & (df_wf["model"] != "MLP_Bounded_DL")].sort_values("oos_r2", ascending=False)
    champion_model_name = str(h5_all_c.iloc[0]["model"])
    champion_oos_r2 = float(h5_all_c.iloc[0]["oos_r2"])

    # Also check best feature set at h=5 (did Set C beat Set A/B on validation?)
    h5_ab_lgb = df_wf[(df_wf["horizon"] == 5) & (df_wf["model"].str.startswith("LightGBM_"))].sort_values("oos_r2", ascending=False)
    h5_ab_rid = df_wf[(df_wf["horizon"] == 5) & (df_wf["model"].str.startswith("Ridge_"))].sort_values("oos_r2", ascending=False)
    print("\nValidation h=5 Feature-Set Ablation (LightGBM):")
    print(h5_ab_lgb[["feature_set", "oos_r2", "mae", "dir_acc_pct"]].to_string(index=False))
    print("\nValidation h=5 Feature-Set Ablation (Ridge):")
    print(h5_ab_rid[["feature_set", "oos_r2", "mae", "dir_acc_pct"]].to_string(index=False))

    # --- Step 4: Phase 9 - Probability Calibration & Split-Conformal Intervals (Validation Only!) ---
    print("\nPhase 9: Fitting Probability Calibration & Adaptive Split-Conformal Intervals on Validation Folds...")
    # Use Fold 1..4 OOF to fit calibration/conformal -> evaluate calibration on Fold 5 (2022-2023) before freezing!
    # Then refit calibrator & conformal quantiles on all Fold 1..5 OOF (or Fold 5 recent regime) for Test!
    y_up_oof = oof_meta_h5["y_up"].to_numpy(int)
    raw_prob_oof = oof_clf_store_h5.get(top1_name, cp_ens)
    fold5_mask = (oof_meta_h5["origin_date"] >= pd.Timestamp("2022-01-01")).to_numpy()
    folds14_mask = ~fold5_mask

    # Platt vs Isotonic fitted on folds 1..4, evaluated on fold 5
    platt_14 = LogisticRegression(C=1.0).fit(raw_prob_oof[folds14_mask].reshape(-1, 1), y_up_oof[folds14_mask])
    prob_platt_f5 = platt_14.predict_proba(raw_prob_oof[fold5_mask].reshape(-1, 1))[:, 1]

    iso_14 = IsotonicRegression(out_of_bounds="clip").fit(raw_prob_oof[folds14_mask], y_up_oof[folds14_mask])
    prob_iso_f5 = iso_14.predict(raw_prob_oof[fold5_mask])

    brier_raw_f5 = brier_score_loss(y_up_oof[fold5_mask], raw_prob_oof[fold5_mask])
    brier_platt_f5 = brier_score_loss(y_up_oof[fold5_mask], prob_platt_f5)
    brier_iso_f5 = brier_score_loss(y_up_oof[fold5_mask], prob_iso_f5)
    ece_raw_f5 = compute_ece(y_up_oof[fold5_mask], raw_prob_oof[fold5_mask])
    ece_platt_f5 = compute_ece(y_up_oof[fold5_mask], prob_platt_f5)
    ece_iso_f5 = compute_ece(y_up_oof[fold5_mask], prob_iso_f5)

    chosen_cal_method = "isotonic" if brier_iso_f5 <= brier_platt_f5 else "platt"
    print(f"  Fold 5 Calibration Check: Raw Brier={brier_raw_f5:.5f} (ECE={ece_raw_f5:.4f}) | Platt={brier_platt_f5:.5f} (ECE={ece_platt_f5:.4f}) | Isotonic={brier_iso_f5:.5f} (ECE={ece_iso_f5:.4f}) -> Chosen={chosen_cal_method}")

    # Split-conformal & volatility-normalized adaptive conformal on Folds 1..4 -> check Fold 5 coverage
    pred_oof = oof_store_h5["Ensemble_Top2"] if "Ensemble" in champion_model_name else oof_store_h5[top1_name]
    abs_res_oof = np.abs(y5_true - pred_oof)
    vol_oof = oof_meta_h5["vol_20"].fillna(oof_meta_h5["vol_20"].median()).clip(lower=1e-4).to_numpy(float)
    norm_res_oof = abs_res_oof / vol_oof

    # Standard split conformal q80, q95 on folds 1..4
    q80_std = float(np.quantile(abs_res_oof[folds14_mask], 0.80))
    q95_std = float(np.quantile(abs_res_oof[folds14_mask], 0.95))
    # Adaptive volatility-normalized conformal q80, q95 on folds 1..4
    q80_adp = float(np.quantile(norm_res_oof[folds14_mask], 0.80))
    q95_adp = float(np.quantile(norm_res_oof[folds14_mask], 0.95))

    cov80_std_f5 = float(np.mean(abs_res_oof[fold5_mask] <= q80_std))
    cov95_std_f5 = float(np.mean(abs_res_oof[fold5_mask] <= q95_std))
    cov80_adp_f5 = float(np.mean(abs_res_oof[fold5_mask] <= q80_adp * vol_oof[fold5_mask]))
    cov95_adp_f5 = float(np.mean(abs_res_oof[fold5_mask] <= q95_adp * vol_oof[fold5_mask]))
    print(f"  Fold 5 Conformal Check: Std(80%={cov80_std_f5:.3f}, 95%={cov95_std_f5:.3f}) vs Adaptive(80%={cov80_adp_f5:.3f}, 95%={cov95_adp_f5:.3f})")

    # Save OOF predictions & validation results
    for k, arr in oof_store_h5.items():
        oof_meta_h5[f"pred_{k}"] = arr
    for k, arr in oof_clf_store_h5.items():
        oof_meta_h5[f"prob_{k}"] = arr
    oof_meta_h5.to_parquet(DATA_V2_DIR / "validation_oof_h5.parquet", index=False)
    df_wf.to_parquet(DATA_V2_DIR / "validation_wf_metrics.parquet", index=False)
    df_wf.to_csv(REPORTS_DIR / "v2_validation_metrics.csv", index=False)

    # Freeze modeling & calibration config before running Test ONCE
    frozen_model_cfg = {
        "frozen_timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "primary_horizon": 5,
        "champion_model": champion_model_name,
        "top1_single_model": top1_name,
        "top2_single_model": top2_name,
        "ensemble_weight_top1": best_w,
        "best_params_by_family": best_params_by_family,
        "chosen_calibration_method": chosen_cal_method,
        "conformal_method": "adaptive_vol_normalized",
        "fold5_calibration_check": {
            "raw_brier": round(brier_raw_f5, 5), "platt_brier": round(brier_platt_f5, 5), "iso_brier": round(brier_iso_f5, 5),
            "raw_ece": round(ece_raw_f5, 5), "platt_ece": round(ece_platt_f5, 5), "iso_ece": round(ece_iso_f5, 5),
        },
        "fold5_conformal_check": {
            "std_cov80": round(cov80_std_f5, 4), "std_cov95": round(cov95_std_f5, 4),
            "adp_cov80": round(cov80_adp_f5, 4), "adp_cov95": round(cov95_adp_f5, 4),
        },
        "hardware": {"device": "CPU (Intel Core i7-12700H)", "threads": NUM_THREADS},
    }
    with open(MODELS_V2_DIR / "frozen_validation_config.json", "w", encoding="utf-8") as f:
        json.dump(frozen_model_cfg, f, indent=2)

    print(f"Phase 8 & 9 Validation Complete in {time.time() - t0:.1f}s. Champion={champion_model_name} (WF OOS R2={champion_oos_r2:+.5f}).")
    return frozen_model_cfg


if __name__ == "__main__":
    run_walk_forward_validation_v2()
