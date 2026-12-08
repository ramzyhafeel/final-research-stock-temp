"""Phase 14: Leakage-Free Multi-Horizon Prediction Engine v2 (Champion Ensemble + Isotonic + Adaptive Conformal)."""

from __future__ import annotations
import json
import re
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple
import joblib
import numpy as np
import pandas as pd
import shap

from src.v2.config_loader import DATA_V2_DIR, MODELS_V2_DIR, RESULTS_DIR
from src.v2.prediction_tracker import log_v2_prediction


class PredictionEngineV2:
    """Serves strictly causal forecasts using champion_bundle.joblib and real CSE state from ml_panel.parquet."""

    def __init__(self) -> None:
        self.bundle: Dict[str, Any] = joblib.load(MODELS_V2_DIR / "champion_bundle.joblib")
        self.registry: Dict[str, Any] = json.loads((RESULTS_DIR / "registry.json").read_text(encoding="utf-8"))
        self.feature_names: List[str] = list(self.bundle["feature_names"])
        self.w_top1: float = float(self.bundle["ensemble_weight_top1"])

        self.df_panel: pd.DataFrame = pd.read_parquet(DATA_V2_DIR / "ml_panel.parquet")
        self.df_events: pd.DataFrame = pd.read_parquet(DATA_V2_DIR / "master_events.parquet")
        self.df_impacts: pd.DataFrame = pd.read_parquet(DATA_V2_DIR / "event_study_stock_impacts.parquet")
        self.selected_stocks: List[Dict[str, Any]] = json.loads((DATA_V2_DIR / "selected_stocks.json").read_text(encoding="utf-8"))
        self.top20_symbols: List[str] = [s["stock_symbol"] for s in self.selected_stocks]
        self.per_stock_h5: Dict[str, Dict[str, Any]] = {
            r["stock_symbol"]: r for r in self.registry["test_evaluation"]["per_stock_h5"]
        }
        self._shap_cache: Dict[int, shap.TreeExplainer] = {}

    def _get_explainer(self, horizon: int) -> shap.TreeExplainer:
        if horizon not in self._shap_cache:
            model = self.bundle["models_by_horizon"][f"h{horizon}"]["xgb_reg"]
            self._shap_cache[horizon] = shap.TreeExplainer(model)
        return self._shap_cache[horizon]

    def _assess_reliability_and_abstention(
        self,
        stock_symbol: str,
        origin_date_str: str,
        vol_20: float,
        mode: str,
    ) -> Tuple[str, bool, str, str]:
        """Returns (reliability_badge, abstained, abstain_reason, freshness_label)."""
        stk_meta = next((s for s in self.selected_stocks if s["stock_symbol"] == stock_symbol), None)
        stk_eval = self.per_stock_h5.get(stock_symbol, {})
        oos_r2 = float(stk_eval.get("oos_r2", -1.0)) if stk_eval else -1.0
        n_events_stk = int(stk_meta.get("train_events_total", 0)) if stk_meta else 0

        # Data freshness age relative to wall clock
        dt_origin = datetime.strptime(origin_date_str, "%Y-%m-%d")
        age_days = (datetime.now() - dt_origin).days
        freshness = f"HISTORICAL_EOD ({origin_date_str})" if age_days > 7 else f"RECENT_EOD ({origin_date_str})"

        reasons: List[str] = []
        if stock_symbol not in self.top20_symbols:
            reasons.append("Stock outside frozen Top-20 universe")
        if oos_r2 <= 0.0:
            reasons.append(f"Negative/zero held-out OOS R² ({oos_r2:+.4f}) for {stock_symbol}")
        if np.isnan(vol_20) or vol_20 > 0.08:
            reasons.append(f"Volatility out of training calibration range (vol_20={vol_20:.4f})")
        if mode == "LIVE" and age_days > 14:
            reasons.append(f"Latest stock close is {age_days} days old ({origin_date_str}); live post-2025 CSE quotes unavailable offline")

        abstained = len(reasons) > 0
        if oos_r2 >= 0.03 and not abstained:
            badge = "MODERATE (Positive Test Skill)"
        elif oos_r2 > 0.0 and mode == "HISTORICAL_REPLAY":
            badge = f"LOW-TO-MODERATE (Test R²={oos_r2:+.4f}, Replay)"
        elif oos_r2 <= 0.0:
            badge = f"LOW / ABSTAIN RECOMMENDED (Test R²={oos_r2:+.4f})"
        else:
            badge = f"CONDITIONAL / STALE QUOTE ({age_days}d lag, n_ev={n_events_stk})"

        return badge, abstained, "; ".join(reasons), freshness

    def _run_horizon(
        self,
        x_row: np.ndarray,
        base_close: float,
        vol_20: float,
        horizon: int,
        actual_ret: Optional[float] = None,
    ) -> Dict[str, Any]:
        hk = f"h{horizon}"
        hm = self.bundle["models_by_horizon"][hk]

        p_xgb_r = float(hm["xgb_reg"].predict(x_row)[0])
        p_hgb_r = float(hm["histgb_reg"].predict(x_row)[0])
        pred_lr = self.w_top1 * p_xgb_r + (1.0 - self.w_top1) * p_hgb_r

        p_xgb_c = float(hm["xgb_clf"].predict_proba(x_row)[:, 1][0])
        p_hgb_c = float(hm["histgb_clf"].predict_proba(x_row)[:, 1][0])
        prob_raw = self.w_top1 * p_xgb_c + (1.0 - self.w_top1) * p_hgb_c
        prob_cal = float(hm["isotonic_calibrator"].predict([prob_raw])[0])
        prob_cal = float(np.clip(prob_cal, 0.01, 0.99))

        conf = hm["conformal"]
        vol_scale = max(float(vol_20), 1e-4)
        half80 = float(conf["q80_adp"]) * vol_scale
        half95 = float(conf["q95_adp"]) * vol_scale

        ci80_lo, ci80_hi = pred_lr - half80, pred_lr + half80
        ci95_lo, ci95_hi = pred_lr - half95, pred_lr + half95

        pred_price = base_close * float(np.exp(pred_lr))
        direction = "UP" if prob_cal >= 0.50 else "DOWN/FLAT"

        out = {
            "horizon": int(horizon),
            "baseline_close": round(base_close, 2),
            "predicted_log_ret": round(pred_lr, 6),
            "predicted_pct_ret": round(pred_lr * 100.0, 3),
            "predicted_price": round(pred_price, 2),
            "prob_up_raw": round(prob_raw, 4),
            "prob_up_calibrated": round(prob_cal, 4),
            "prob_down_calibrated": round(1.0 - prob_cal, 4),
            "predicted_direction": direction,
            "ci80_ret_lo": round(ci80_lo * 100.0, 3),
            "ci80_ret_hi": round(ci80_hi * 100.0, 3),
            "ci95_ret_lo": round(ci95_lo * 100.0, 3),
            "ci95_ret_hi": round(ci95_hi * 100.0, 3),
            "ci80_price_lo": round(base_close * float(np.exp(ci80_lo)), 2),
            "ci80_price_hi": round(base_close * float(np.exp(ci80_hi)), 2),
            "ci95_price_lo": round(base_close * float(np.exp(ci95_lo)), 2),
            "ci95_price_hi": round(base_close * float(np.exp(ci95_hi)), 2),
            "conformal_emp80_test_pct": round(float(conf["test_cov80_adp"]) * 100.0, 2),
            "conformal_emp95_test_pct": round(float(conf["test_cov95_adp"]) * 100.0, 2),
        }
        if actual_ret is not None and pd.notna(actual_ret):
            act_lr = float(actual_ret)
            out["actual_log_ret"] = round(act_lr, 6)
            out["actual_pct_ret"] = round(act_lr * 100.0, 3)
            out["actual_price"] = round(base_close * float(np.exp(act_lr)), 2)
            out["inside_80"] = bool(ci80_lo <= act_lr <= ci80_hi)
            out["inside_95"] = bool(ci95_lo <= act_lr <= ci95_hi)
            out["direction_correct"] = bool((prob_cal >= 0.5) == (act_lr > 0.0))
        return out

    def _explain_shap(self, x_row: np.ndarray, horizon: int = 5, top_k: int = 10) -> Dict[str, Any]:
        expl = self._get_explainer(horizon)
        sv = expl.shap_values(x_row)[0]
        base_val = float(np.asarray(expl.expected_value).ravel()[0])
        items = []
        for fname, fval, sval in zip(self.feature_names, x_row[0], sv):
            items.append({
                "feature": fname,
                "value": round(float(fval), 4) if pd.notna(fval) else None,
                "shap_log_ret": round(float(sval), 6),
                "shap_pct": round(float(sval) * 100.0, 4),
            })
        items.sort(key=lambda d: abs(d["shap_log_ret"]), reverse=True)
        return {
            "horizon": horizon,
            "base_value_pct": round(base_val * 100.0, 4),
            "top_drivers": items[:top_k],
            "non_causal_caveat": (
                "SHAP attribution explains how the frozen XGBoost component decomposed this prediction across "
                "correlated technical, macro, and political-timing features. It does NOT establish causal impact."
            ),
        }

    def find_similar_historical_events(
        self,
        category: str,
        headline: str,
        stock_symbol: str,
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        sub_imp = self.df_impacts[self.df_impacts["stock_symbol"] == stock_symbol].copy()
        if sub_imp.empty:
            sub_imp = self.df_impacts.copy()
        cat_imp = sub_imp[sub_imp["event_category"] == category].copy()
        if cat_imp.empty:
            cat_imp = sub_imp.copy()

        q_tokens = set(re.findall(r"\b[a-z]{3,}\b", headline.lower()))
        scored = []
        for _, r in cat_imp.drop_duplicates(subset=["event_id"]).iterrows():
            txt = f"{r.get('event_title', '')} {r.get('event_description', '')}".lower()
            t_tokens = set(re.findall(r"\b[a-z]{3,}\b", txt))
            union = q_tokens | t_tokens
            sim = (len(q_tokens & t_tokens) / len(union)) if union else 0.0
            scored.append({
                "event_id": r["event_id"],
                "event_date": str(r["event_date"])[:10],
                "t0_date": str(r["t0_date"])[:10],
                "event_category": r["event_category"],
                "event_stage": str(r.get("event_stage", "None")),
                "event_title": r["event_title"],
                "jaccard_sim": round(sim, 3),
                "car_mm_0_p1_pct": round(float(r["car_mm_0_p1"]) * 100.0, 2) if pd.notna(r.get("car_mm_0_p1")) else None,
                "car_mm_0_p5_pct": round(float(r["car_mm_0_p5"]) * 100.0, 2) if pd.notna(r.get("car_mm_0_p5")) else None,
                "car_mm_0_p21_pct": round(float(r["car_mm_0_p21"]) * 100.0, 2) if pd.notna(r.get("car_mm_0_p21")) else None,
            })
        scored.sort(key=lambda d: (d["jaccard_sim"], d["event_date"]), reverse=True)
        return scored[:top_k]

    def _inject_event_flags(self, s_row: pd.Series, category: str, stage: str = "None", election_type: str = "None") -> pd.Series:
        s = s_row.copy()
        for prefix in ["pol", "arr", "el"]:
            s[f"{prefix}_arrival"] = 0.0
            s[f"{prefix}_in_0_2"] = 0.0
            s[f"{prefix}_in_0_7"] = 0.0
        if category == "GOVERNMENT_POLICY":
            s["pol_arrival"] = 1.0
            s["pol_in_0_2"] = 1.0
            s["pol_in_0_7"] = 1.0
            s["pol_in_0_30"] = 1.0
            s["pol_days_since"] = 0.0
        elif category == "POLITICAL_ARREST":
            s["arr_arrival"] = 1.0
            s["arr_in_0_2"] = 1.0
            s["arr_in_0_7"] = 1.0
            s["arr_in_0_30"] = 1.0
            s["arr_days_since"] = 0.0
        elif category == "ELECTION":
            s["el_arrival"] = 1.0
            s["el_in_0_2"] = 1.0
            s["el_in_0_7"] = 1.0
            s["el_in_0_30"] = 1.0
            s["el_days_since"] = 0.0
            if stage == "Polling_Result":
                s["el_in_polling_5"] = 1.0
            elif stage == "Announcement_Dissolution":
                s["el_in_ann_5"] = 1.0
            if election_type == "Presidential":
                s["el_in_pres_5"] = 1.0
            elif election_type == "Parliamentary":
                s["el_in_parl_5"] = 1.0
            elif election_type == "Provincial":
                s["el_in_prov_5"] = 1.0
        return s

    def predict_live_or_hypothetical(
        self,
        stock_symbol: str,
        category: str,
        headline: str,
        mode: str = "LIVE",
        stage: str = "None",
        election_type: str = "None",
        article_id: Optional[str] = None,
        horizons: Tuple[int, ...] = (1, 5, 21),
        log_to_tracker: bool = True,
    ) -> Dict[str, Any]:
        sub = self.df_panel[self.df_panel["stock_symbol"] == stock_symbol].sort_values("origin_date")
        if sub.empty:
            raise ValueError(f"Stock {stock_symbol} not in frozen v2 Top-20 universe.")
        latest = sub.iloc[-1].copy()
        origin_date_str = str(latest["origin_date"])[:10]
        base_close = float(latest["adj_close"])
        vol_20 = float(latest.get("vol_20", 0.02))

        feat_series = self._inject_event_flags(latest, category=category, stage=stage, election_type=election_type)
        x_row = feat_series[self.feature_names].to_numpy(dtype=float).reshape(1, -1)

        badge, abstained, abstain_reason, freshness = self._assess_reliability_and_abstention(
            stock_symbol, origin_date_str, vol_20, mode=mode
        )
        if mode == "HYPOTHETICAL":
            freshness = f"HYPOTHETICAL SIMULATION ON {origin_date_str} STATE"

        forecasts = [self._run_horizon(x_row, base_close, vol_20, h) for h in horizons]
        shap_h5 = self._explain_shap(x_row, horizon=5 if 5 in horizons else horizons[0])
        similar = self.find_similar_historical_events(category, headline, stock_symbol, top_k=5)

        if log_to_tracker:
            snap = {k: round(float(feat_series[k]), 5) if pd.notna(feat_series[k]) else None for k in ["ret_lag1", "ret_lag5", "vol_20", "aspi_vol_20", "pol_arrival", "arr_arrival", "el_arrival"]}
            for fc in forecasts:
                log_v2_prediction({
                    "mode": mode,
                    "article_id": article_id,
                    "headline": headline,
                    "event_category": category,
                    "event_stage": stage,
                    "stock_symbol": stock_symbol,
                    "origin_date": origin_date_str,
                    "horizon": fc["horizon"],
                    "baseline_close": base_close,
                    "predicted_log_ret": fc["predicted_log_ret"],
                    "predicted_pct_ret": fc["predicted_pct_ret"],
                    "predicted_price": fc["predicted_price"],
                    "prob_up_calibrated": fc["prob_up_calibrated"],
                    "predicted_direction": fc["predicted_direction"],
                    "ci80_ret_lo": fc["ci80_ret_lo"],
                    "ci80_ret_hi": fc["ci80_ret_hi"],
                    "ci95_ret_lo": fc["ci95_ret_lo"],
                    "ci95_ret_hi": fc["ci95_ret_hi"],
                    "ci80_price_lo": fc["ci80_price_lo"],
                    "ci80_price_hi": fc["ci80_price_hi"],
                    "ci95_price_lo": fc["ci95_price_lo"],
                    "ci95_price_hi": fc["ci95_price_hi"],
                    "reliability_badge": badge,
                    "abstained": abstained,
                    "abstain_reason": abstain_reason,
                    "data_freshness": freshness,
                    "model_version": self.bundle["version"],
                    "config_hash": self.registry["run_metadata"]["config_hash"],
                    "git_commit": self.registry["run_metadata"]["git_commit"],
                    "feature_snapshot": snap,
                    "prediction_status": "PENDING",
                })

        return {
            "mode": mode,
            "stock_symbol": stock_symbol,
            "origin_date": origin_date_str,
            "baseline_close": round(base_close, 2),
            "event_category": category,
            "event_stage": stage,
            "headline": headline,
            "reliability_badge": badge,
            "abstained": abstained,
            "abstain_reason": abstain_reason,
            "data_freshness": freshness,
            "forecasts": forecasts,
            "shap": shap_h5,
            "similar_events": similar,
        }

    def predict_historical_replay(
        self,
        event_id: str,
        stock_symbol: str,
        horizons: Tuple[int, ...] = (1, 5, 21),
        log_to_tracker: bool = True,
    ) -> Dict[str, Any]:
        ev_rows = self.df_events[self.df_events["event_id"] == event_id]
        if ev_rows.empty:
            raise ValueError(f"Event {event_id} not found in master_events.parquet.")
        ev = ev_rows.iloc[0]
        t0_dt = pd.Timestamp(ev["t0_date"])

        sub = self.df_panel[self.df_panel["stock_symbol"] == stock_symbol].sort_values("origin_date")
        # Exact causal origin row: strictly the session on t0 - 1 (last close before t0), or exact active_event_id match
        m_exact = sub[sub["active_event_id"] == event_id]
        if m_exact.empty:
            prior = sub[sub["origin_date"] < t0_dt]
            if prior.empty:
                raise ValueError(f"No trading history for {stock_symbol} at event {event_id} ({t0_dt.date()}).")
            row = prior.iloc[-1]
        else:
            row = m_exact.iloc[0]

        origin_date_str = str(row["origin_date"])[:10]
        base_close = float(row["adj_close"])
        vol_20 = float(row.get("vol_20", 0.02))
        x_row = row[self.feature_names].to_numpy(dtype=float).reshape(1, -1)

        badge, abstained, abstain_reason, freshness = self._assess_reliability_and_abstention(
            stock_symbol, origin_date_str, vol_20, mode="HISTORICAL_REPLAY"
        )
        freshness = f"CAUSAL REPLAY ({str(row['partition']).upper()}, Origin {origin_date_str})"

        forecasts = []
        for h in horizons:
            act = row.get(f"target_ret_{h}")
            fc = self._run_horizon(x_row, base_close, vol_20, h, actual_ret=act)
            forecasts.append(fc)

        shap_h5 = self._explain_shap(x_row, horizon=5 if 5 in horizons else horizons[0])
        similar = self.find_similar_historical_events(str(ev["event_category"]), str(ev["event_title"]), stock_symbol, top_k=5)

        if log_to_tracker:
            snap = {k: round(float(row[k]), 5) if pd.notna(row[k]) else None for k in ["ret_lag1", "ret_lag5", "vol_20", "aspi_vol_20", "pol_arrival", "arr_arrival", "el_arrival"]}
            for fc in forecasts:
                act_lr = fc.get("actual_log_ret")
                act_px = fc.get("actual_price")
                log_v2_prediction({
                    "mode": f"HISTORICAL_REPLAY ({str(row['partition']).upper()})",
                    "event_id": event_id,
                    "headline": str(ev["event_title"]),
                    "event_category": str(ev["event_category"]),
                    "event_stage": str(ev.get("event_stage", "None")),
                    "stock_symbol": stock_symbol,
                    "origin_date": origin_date_str,
                    "horizon": fc["horizon"],
                    "baseline_close": base_close,
                    "predicted_log_ret": fc["predicted_log_ret"],
                    "predicted_pct_ret": fc["predicted_pct_ret"],
                    "predicted_price": fc["predicted_price"],
                    "prob_up_calibrated": fc["prob_up_calibrated"],
                    "predicted_direction": fc["predicted_direction"],
                    "ci80_ret_lo": fc["ci80_ret_lo"],
                    "ci80_ret_hi": fc["ci80_ret_hi"],
                    "ci95_ret_lo": fc["ci95_ret_lo"],
                    "ci95_ret_hi": fc["ci95_ret_hi"],
                    "ci80_price_lo": fc["ci80_price_lo"],
                    "ci80_price_hi": fc["ci80_price_hi"],
                    "ci95_price_lo": fc["ci95_price_lo"],
                    "ci95_price_hi": fc["ci95_price_hi"],
                    "reliability_badge": badge,
                    "abstained": abstained,
                    "abstain_reason": abstain_reason,
                    "data_freshness": freshness,
                    "model_version": self.bundle["version"],
                    "config_hash": self.registry["run_metadata"]["config_hash"],
                    "git_commit": self.registry["run_metadata"]["git_commit"],
                    "feature_snapshot": snap,
                    "actual_close": act_px,
                    "actual_log_ret": act_lr,
                    "abs_error": round(abs(act_lr - fc["predicted_log_ret"]), 6) if act_lr is not None else None,
                    "direction_correct": int(fc["direction_correct"]) if "direction_correct" in fc else None,
                    "prediction_status": "MATURED" if act_lr is not None else "PENDING",
                })

        return {
            "mode": f"HISTORICAL_REPLAY ({str(row['partition']).upper()})",
            "event_id": event_id,
            "stock_symbol": stock_symbol,
            "origin_date": origin_date_str,
            "t0_date": str(ev["t0_date"])[:10],
            "baseline_close": round(base_close, 2),
            "event_category": str(ev["event_category"]),
            "event_stage": str(ev.get("event_stage", "None")),
            "headline": str(ev["event_title"]),
            "reliability_badge": badge,
            "abstained": abstained,
            "abstain_reason": abstain_reason,
            "data_freshness": freshness,
            "forecasts": forecasts,
            "shap": shap_h5,
            "similar_events": similar,
        }
