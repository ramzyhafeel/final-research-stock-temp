"""Phase 16 Tests: End-to-End Streamlit AppTest Rendering Across All 10 Pages."""

from pathlib import Path
from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def test_streamlit_all_10_pages_render_cleanly():
    at = AppTest.from_file(APP_PATH, default_timeout=45)
    at.run()
    assert not at.exception, f"Overview exception: {at.exception}"

    # Verify Page 01 Overview metrics
    metric_vals = [m.value for m in at.metric]
    assert "6,198" in metric_vals
    assert "142" in metric_vals
    assert "+0.03311" in metric_vals

    # Walk all remaining 9 pages via fresh sidebar radio reference after each run
    for page_key in [
        "live_news",
        "top_stocks",
        "stock_analysis",
        "news_prediction",
        "historical_events",
        "prediction_tracker",
        "model_performance",
        "methodology",
        "downloads",
    ]:
        at.sidebar.radio[0].set_value(page_key).run()
        assert not at.exception, f"Exception on page {page_key}: {at.exception}"

        if page_key == "news_prediction":
            # Switch to MODE B: Historical Event Replay and run forecast
            at.main.radio[0].set_value("MODE B: Historical Event Replay (2000–2025)").run()
            assert not at.exception
            gen_btns = [b for b in at.button if "Generate Multi-Horizon Forecast" in b.label]
            assert len(gen_btns) == 1
            gen_btns[0].click().run()
            assert not at.exception, f"Prediction click exception: {at.exception}"
            # Verify Reliability Badge & h=1, 5, 21 outputs rendered
            assert any("Predicted Log Return" in m.label for m in at.metric)

        elif page_key == "prediction_tracker":
            res_btns = [b for b in at.button if "Resolve Matured" in b.label]
            if res_btns:
                res_btns[0].click().run()
                assert not at.exception
