"""
tests/test_prediction_engine.py
Unit tests for NewsPredictionEngine:
- Prediction generation
- Direction classification
- Empirical prediction intervals
- SHAP explainability decomposition
"""

import pytest
from src.ml.prediction_engine import NewsPredictionEngine

def test_prediction_generation():
    engine = NewsPredictionEngine()
    
    sample_article = {
        "article_id": "TEST-ART-001",
        "title": "Central Bank of Sri Lanka announces policy rate reduction",
        "description": "Monetary Board cuts policy rates by 50 basis points to stimulate economic growth.",
        "source_name": "Daily FT",
        "event_category": "GOVERNMENT_POLICY",
        "event_subcategory": "Monetary Policy & Interest Rates"
    }
    
    pred = engine.generate_prediction(sample_article, "COMB.N0000", horizon=1)
    
    assert "prediction_id" in pred
    assert pred["stock_symbol"] == "COMB.N0000"
    assert pred["baseline_price"] > 0
    assert pred["estimated_future_price"] > 0
    assert pred["predicted_direction"] in ["UP", "DOWN", "STABLE"]
    assert "direction_probability" in pred
    assert "UP" in pred["direction_probability"]
    
    # Check prediction interval
    interval = pred["prediction_interval"]
    assert interval["lower_price"] <= pred["estimated_future_price"] <= interval["upper_price"]
    
    # Check explainability
    explanation = pred["explanation"]
    assert "feature_contributions" in explanation
    assert len(explanation["feature_contributions"]) > 0
