"""Phase 15: Honest v2 Prediction Tracker & SQLite Audit Trail."""

from __future__ import annotations
import json
import sqlite3
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd

from src.v2.config_loader import DATA_V2_DIR, WORKSPACE_DIR

DB_PATH = WORKSPACE_DIR / "data" / "news_cache" / "cse_newspredict.db"
DB_PATH.parent.mkdir(parents=True, exist_ok=True)


def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_v2_tables() -> None:
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS predictions_v2 (
            prediction_id TEXT PRIMARY KEY,
            mode TEXT NOT NULL,
            article_id TEXT,
            headline TEXT,
            event_id TEXT,
            event_category TEXT,
            event_stage TEXT,
            stock_symbol TEXT NOT NULL,
            origin_date TEXT NOT NULL,
            prediction_timestamp TEXT NOT NULL,
            horizon INTEGER NOT NULL,
            maturity_date TEXT,
            baseline_close REAL NOT NULL,
            predicted_log_ret REAL NOT NULL,
            predicted_pct_ret REAL NOT NULL,
            predicted_price REAL NOT NULL,
            prob_up_calibrated REAL NOT NULL,
            predicted_direction TEXT NOT NULL,
            ci80_ret_lo REAL,
            ci80_ret_hi REAL,
            ci95_ret_lo REAL,
            ci95_ret_hi REAL,
            ci80_price_lo REAL,
            ci80_price_hi REAL,
            ci95_price_lo REAL,
            ci95_price_hi REAL,
            reliability_badge TEXT,
            abstained INTEGER DEFAULT 0,
            abstain_reason TEXT,
            data_freshness TEXT,
            model_version TEXT NOT NULL,
            config_hash TEXT,
            git_commit TEXT,
            feature_snapshot_json TEXT,
            actual_close REAL,
            actual_log_ret REAL,
            abs_error REAL,
            direction_correct INTEGER,
            prediction_status TEXT DEFAULT 'PENDING'
        );
        """
    )
    conn.commit()
    conn.close()


def log_v2_prediction(record: Dict[str, Any]) -> str:
    init_v2_tables()
    pid = record.get("prediction_id") or f"V2-{datetime.now().strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:6].upper()}"
    row = {
        "prediction_id": pid,
        "mode": record.get("mode", "LIVE"),
        "article_id": record.get("article_id"),
        "headline": record.get("headline", ""),
        "event_id": record.get("event_id"),
        "event_category": record.get("event_category", "OTHER"),
        "event_stage": record.get("event_stage", "None"),
        "stock_symbol": record["stock_symbol"],
        "origin_date": record["origin_date"],
        "prediction_timestamp": record.get("prediction_timestamp", datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        "horizon": int(record["horizon"]),
        "maturity_date": record.get("maturity_date"),
        "baseline_close": float(record["baseline_close"]),
        "predicted_log_ret": float(record["predicted_log_ret"]),
        "predicted_pct_ret": float(record["predicted_pct_ret"]),
        "predicted_price": float(record["predicted_price"]),
        "prob_up_calibrated": float(record["prob_up_calibrated"]),
        "predicted_direction": str(record["predicted_direction"]),
        "ci80_ret_lo": record.get("ci80_ret_lo"),
        "ci80_ret_hi": record.get("ci80_ret_hi"),
        "ci95_ret_lo": record.get("ci95_ret_lo"),
        "ci95_ret_hi": record.get("ci95_ret_hi"),
        "ci80_price_lo": record.get("ci80_price_lo"),
        "ci80_price_hi": record.get("ci80_price_hi"),
        "ci95_price_lo": record.get("ci95_price_lo"),
        "ci95_price_hi": record.get("ci95_price_hi"),
        "reliability_badge": record.get("reliability_badge", "MEDIUM"),
        "abstained": int(bool(record.get("abstained", False))),
        "abstain_reason": record.get("abstain_reason", ""),
        "data_freshness": record.get("data_freshness", "HISTORICAL_EOD"),
        "model_version": record.get("model_version", "v2.0-Ensemble_XGBoost_HistGB"),
        "config_hash": record.get("config_hash", ""),
        "git_commit": record.get("git_commit", ""),
        "feature_snapshot_json": json.dumps(record.get("feature_snapshot", {})),
        "actual_close": record.get("actual_close"),
        "actual_log_ret": record.get("actual_log_ret"),
        "abs_error": record.get("abs_error"),
        "direction_correct": record.get("direction_correct"),
        "prediction_status": record.get("prediction_status", "PENDING"),
    }
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        """
        INSERT OR REPLACE INTO predictions_v2 (
            prediction_id, mode, article_id, headline, event_id, event_category, event_stage,
            stock_symbol, origin_date, prediction_timestamp, horizon, maturity_date,
            baseline_close, predicted_log_ret, predicted_pct_ret, predicted_price,
            prob_up_calibrated, predicted_direction,
            ci80_ret_lo, ci80_ret_hi, ci95_ret_lo, ci95_ret_hi,
            ci80_price_lo, ci80_price_hi, ci95_price_lo, ci95_price_hi,
            reliability_badge, abstained, abstain_reason, data_freshness,
            model_version, config_hash, git_commit, feature_snapshot_json,
            actual_close, actual_log_ret, abs_error, direction_correct, prediction_status
        ) VALUES (
            :prediction_id, :mode, :article_id, :headline, :event_id, :event_category, :event_stage,
            :stock_symbol, :origin_date, :prediction_timestamp, :horizon, :maturity_date,
            :baseline_close, :predicted_log_ret, :predicted_pct_ret, :predicted_price,
            :prob_up_calibrated, :predicted_direction,
            :ci80_ret_lo, :ci80_ret_hi, :ci95_ret_lo, :ci95_ret_hi,
            :ci80_price_lo, :ci80_price_hi, :ci95_price_lo, :ci95_price_hi,
            :reliability_badge, :abstained, :abstain_reason, :data_freshness,
            :model_version, :config_hash, :git_commit, :feature_snapshot_json,
            :actual_close, :actual_log_ret, :abs_error, :direction_correct, :prediction_status
        )
        """,
        row,
    )
    conn.commit()
    conn.close()
    return pid


def get_v2_predictions(limit: int = 200) -> List[Dict[str, Any]]:
    init_v2_tables()
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("SELECT * FROM predictions_v2 ORDER BY prediction_timestamp DESC LIMIT ?", (limit,))
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


def resolve_matured_v2_predictions() -> int:
    """Checks PENDING rows against cleaned_stock_data.parquet using h trading sessions after origin_date."""
    init_v2_tables()
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("SELECT * FROM predictions_v2 WHERE prediction_status = 'PENDING'")
    pending = [dict(r) for r in cur.fetchall()]
    if not pending:
        conn.close()
        return 0

    stk_path = DATA_V2_DIR / "cleaned_stock_data.parquet"
    if not stk_path.exists():
        conn.close()
        return 0

    df_stk = pd.read_parquet(stk_path, columns=["stock_symbol", "date", "adj_close"])
    df_stk["date_str"] = pd.to_datetime(df_stk["date"]).dt.strftime("%Y-%m-%d")

    resolved = 0
    for row in pending:
        sym = row["stock_symbol"]
        orig = row["origin_date"]
        h = int(row["horizon"])
        sub = df_stk[df_stk["stock_symbol"] == sym].sort_values("date_str").reset_index(drop=True)
        idx_match = sub.index[sub["date_str"] == orig].tolist()
        if not idx_match:
            continue
        i0 = idx_match[0]
        if i0 + h >= len(sub):
            continue
        target_row = sub.iloc[i0 + h]
        actual_close = float(target_row["adj_close"])
        base_close = float(row["baseline_close"])
        if base_close <= 0 or actual_close <= 0:
            continue
        actual_lr = float(np.log(actual_close / base_close))
        abs_err = abs(actual_lr - float(row["predicted_log_ret"]))
        pred_up = float(row["prob_up_calibrated"]) >= 0.5
        act_up = actual_lr > 0.0
        dir_ok = 1 if (pred_up == act_up) else 0
        cur.execute(
            """
            UPDATE predictions_v2
            SET actual_close = ?, actual_log_ret = ?, abs_error = ?, direction_correct = ?,
                maturity_date = ?, prediction_status = 'MATURED'
            WHERE prediction_id = ?
            """,
            (actual_close, round(actual_lr, 6), round(abs_err, 6), dir_ok, str(target_row["date_str"]), row["prediction_id"]),
        )
        resolved += 1

    conn.commit()
    conn.close()
    return resolved


def seed_initial_replay_audit_entries() -> int:
    """If predictions_v2 is empty, seed 3 real frozen-test 2024 historical event replays from ml_panel (zero fake data)."""
    init_v2_tables()
    if len(get_v2_predictions(limit=5)) > 0:
        return 0
    # Deferred import to avoid circular dependency
    from src.v2.prediction_engine import PredictionEngineV2

    eng = PredictionEngineV2()
    seeds = [
        ("EL-2024-0043", "COMB.N0000"),
        ("EL-2024-0043", "JKH.N0000"),
        ("GP-2024-0062", "HNB.N0000"),
    ]
    count = 0
    for ev_id, sym in seeds:
        try:
            res = eng.predict_historical_replay(ev_id, sym, horizons=(5,), log_to_tracker=True)
            if res and res.get("forecasts"):
                count += 1
        except Exception:
            continue
    return count
