"""Phase 16 Tests: Registry Consistency, Excel Reports, PredictionEngineV2 & UI Smoke Checks."""

import importlib
import pandas as pd
from src.v2.config_loader import REPORTS_DIR
from src.v2.prediction_engine import PredictionEngineV2
from src.v2.registry_check import verify_registry_and_charts


def test_registry_and_charts_consistency():
    res = verify_registry_and_charts()
    assert res["status"] == "PASS"
    assert res["charts_count"] == 20


def test_excel_workbooks_readable():
    for fname in ["Event_Study_Results_v2.xlsx", "All_Stock_Rankings_v2.xlsx", "Feature_Dictionary_v2.xlsx"]:
        p = REPORTS_DIR / fname
        assert p.exists()
        xl = pd.ExcelFile(p)
        assert len(xl.sheet_names) >= 1
        df0 = pd.read_excel(p, sheet_name=xl.sheet_names[0])
        assert len(df0) > 0


def test_prediction_engine_v2_and_abstention():
    eng = PredictionEngineV2()
    # Replay on held-out Test stock with positive test R2 (COMB.N0000)
    rep = eng.predict_historical_replay("EL-2024-0043", "COMB.N0000", horizons=(1, 5, 21), log_to_tracker=False)
    assert len(rep["forecasts"]) == 3
    for fc in rep["forecasts"]:
        assert fc["ci95_price_lo"] < fc["predicted_price"] < fc["ci95_price_hi"]
        assert 0.01 <= fc["prob_up_calibrated"] <= 0.99
    assert "causal" in rep["shap"]["non_causal_caveat"].lower()
    assert len(rep["similar_events"]) > 0

    # Abstention triggers cleanly on SHL.N0000 (negative Test OOS R2) and stale LIVE quote
    rep_neg = eng.predict_historical_replay("EL-2024-0043", "SHL.N0000", horizons=(5,), log_to_tracker=False)
    assert rep_neg["abstained"] is True
    live_stale = eng.predict_live_or_hypothetical("COMB.N0000", "GOVERNMENT_POLICY", "CBSL budget policy update", mode="LIVE", log_to_tracker=False)
    assert live_stale["abstained"] is True


def test_views_importable():
    view_modules = [
        "views.overview",
        "views.live_news",
        "views.top_stocks",
        "views.stock_analysis",
        "views.news_prediction",
        "views.historical_events",
        "views.prediction_tracker",
        "views.model_performance",
        "views.methodology",
        "views.downloads",
    ]
    for mod in view_modules:
        m = importlib.import_module(mod)
        assert m is not None
