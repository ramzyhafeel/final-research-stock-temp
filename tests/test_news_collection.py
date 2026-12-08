"""
tests/test_news_collection.py
Unit tests for news collection, source registry, NLP classification, and deduplication.
"""

import pytest
from src.news.source_registry import DEFAULT_SOURCES
from src.news.news_classifier import classify_news_text, is_sri_lanka_relevant
from src.news.news_deduplication import normalize_title, deduplicate_articles

def test_source_registry():
    assert len(DEFAULT_SOURCES) >= 5, "Should have at least 5 registered original sources"
    names = [s.source_name for s in DEFAULT_SOURCES]
    assert "Daily Mirror Sri Lanka" in names
    assert "Daily FT (Financial Times Sri Lanka)" in names
    assert "Central Bank of Sri Lanka (Press Releases)" in names

def test_sri_lanka_relevance_filter():
    assert is_sri_lanka_relevant("President of Sri Lanka convenes emergency cabinet")
    assert is_sri_lanka_relevant("Colombo Stock Exchange ASPI gains 50 points")
    assert not is_sri_lanka_relevant("Federal Reserve hikes interest rates in Washington DC")

def test_news_classification_categories():
    # 1. Government Policy
    cat1, sub1, score1 = classify_news_text("Ministry of Finance increases VAT and income tax surcharges", "New fiscal regulations gazetted by the government.")
    assert cat1 == "GOVERNMENT_POLICY"
    assert "Tax" in sub1
    assert score1 >= 0.5

    # 2. Political Arrest
    cat2, sub2, score2 = classify_news_text("Former Minister arrested by CID and remanded by Colombo Magistrate Court", "Bribery commission files charges against parliamentarian.")
    assert cat2 == "POLITICAL_ARREST"
    assert score2 >= 0.5

    # 3. Election
    cat3, sub3, score3 = classify_news_text("Election Commission announces date for Presidential Election", "Nominations open across all 22 electoral districts.")
    assert cat3 == "ELECTION"
    assert "Presidential" in sub3
    assert score3 >= 0.5

def test_news_deduplication():
    arts = [
        {"title": "Central Bank cuts interest rates by 50 basis points", "source": "Daily FT"},
        {"title": "Central Bank cuts policy interest rates by 50 bps", "source": "Daily Mirror"},
        {"title": "Supreme Court dismisses fundamental rights petition", "source": "Ada Derana"}
    ]
    clustered = deduplicate_articles(arts, similarity_threshold=0.4)
    assert len(clustered) == 3
    # First two should share the same cluster ID
    assert clustered[0]["event_cluster_id"] == clustered[1]["event_cluster_id"]
    # Third should be a distinct cluster
    assert clustered[0]["event_cluster_id"] != clustered[2]["event_cluster_id"]
