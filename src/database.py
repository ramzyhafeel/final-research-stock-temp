"""
src/database.py
Local SQLite storage for:
1. Collected News Articles & Metadata
2. Prediction Audit Trail & Tracking
3. Market Data Cache
"""

import os
import sqlite3
import json
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any, Optional

WORKSPACE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = WORKSPACE_DIR / "data" / "news_cache" / "cse_newspredict.db"

os.makedirs(DB_PATH.parent, exist_ok=True)

def get_db_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # News Articles Table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS news_articles (
        article_id TEXT PRIMARY KEY,
        title TEXT NOT NULL,
        description TEXT,
        source_name TEXT NOT NULL,
        article_url TEXT NOT NULL UNIQUE,
        published_at TEXT,
        first_seen_at TEXT NOT NULL,
        fetched_at TEXT NOT NULL,
        language TEXT DEFAULT 'English',
        event_category TEXT DEFAULT 'OTHER',
        event_subcategory TEXT,
        classification_score REAL DEFAULT 0.0,
        event_cluster_id TEXT,
        article_status TEXT DEFAULT 'ACTIVE'
    );
    """)

    # Prediction Tracker Table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS predictions (
        prediction_id TEXT PRIMARY KEY,
        article_id TEXT,
        event_cluster_id TEXT,
        stock_symbol TEXT NOT NULL,
        prediction_timestamp TEXT NOT NULL,
        baseline_price REAL NOT NULL,
        predicted_return REAL NOT NULL,
        predicted_price REAL NOT NULL,
        predicted_direction TEXT NOT NULL,
        prediction_horizon INTEGER NOT NULL,
        forecast_maturity_date TEXT,
        model_version TEXT NOT NULL,
        feature_snapshot TEXT,
        actual_future_price REAL,
        actual_future_return REAL,
        prediction_error REAL,
        prediction_status TEXT DEFAULT 'PENDING',
        FOREIGN KEY (article_id) REFERENCES news_articles (article_id)
    );
    """)

    # Market Cache Table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS market_quotes (
        stock_symbol TEXT NOT NULL,
        quote_date TEXT NOT NULL,
        open_price REAL,
        high_price REAL,
        low_price REAL,
        close_price REAL,
        volume REAL,
        turnover REAL,
        aspi REAL,
        data_freshness TEXT DEFAULT 'HISTORICAL',
        updated_at TEXT NOT NULL,
        PRIMARY KEY (stock_symbol, quote_date)
    );
    """)

    # Source Health Log Table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS source_health (
        source_id TEXT PRIMARY KEY,
        source_name TEXT NOT NULL,
        last_attempt TEXT,
        last_success TEXT,
        articles_fetched_count INTEGER DEFAULT 0,
        status_code TEXT,
        last_error TEXT
    );
    """)

    conn.commit()
    conn.close()

def insert_or_update_article(article: Dict[str, Any]) -> bool:
    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        cursor.execute("""
        INSERT INTO news_articles (
            article_id, title, description, source_name, article_url,
            published_at, first_seen_at, fetched_at, language,
            event_category, event_subcategory, classification_score,
            event_cluster_id, article_status
        ) VALUES (
            :article_id, :title, :description, :source_name, :article_url,
            :published_at, :first_seen_at, :fetched_at, :language,
            :event_category, :event_subcategory, :classification_score,
            :event_cluster_id, :article_status
        )
        ON CONFLICT(article_url) DO UPDATE SET
            title=excluded.title,
            description=excluded.description,
            event_category=excluded.event_category,
            event_subcategory=excluded.event_subcategory,
            classification_score=excluded.classification_score,
            fetched_at=excluded.fetched_at;
        """, article)
        conn.commit()
        return True
    except Exception as e:
        print(f"DB Error inserting article: {e}")
        return False
    finally:
        conn.close()

def get_articles(category: Optional[str] = None, limit: int = 100) -> List[Dict[str, Any]]:
    conn = get_db_connection()
    cursor = conn.cursor()
    if category and category != "ALL":
        cursor.execute("""
        SELECT * FROM news_articles 
        WHERE event_category = ?
        ORDER BY published_at DESC, fetched_at DESC LIMIT ?
        """, (category, limit))
    else:
        cursor.execute("""
        SELECT * FROM news_articles 
        ORDER BY published_at DESC, fetched_at DESC LIMIT ?
        """, (limit,))
    rows = cursor.fetchall()
    conn.close()
    return [dict(r) for r in rows]

def insert_prediction(pred: Dict[str, Any]) -> bool:
    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        cursor.execute("""
        INSERT INTO predictions (
            prediction_id, article_id, event_cluster_id, stock_symbol,
            prediction_timestamp, baseline_price, predicted_return,
            predicted_price, predicted_direction, prediction_horizon,
            forecast_maturity_date, model_version, feature_snapshot,
            actual_future_price, actual_future_return, prediction_error,
            prediction_status
        ) VALUES (
            :prediction_id, :article_id, :event_cluster_id, :stock_symbol,
            :prediction_timestamp, :baseline_price, :predicted_return,
            :predicted_price, :predicted_direction, :prediction_horizon,
            :forecast_maturity_date, :model_version, :feature_snapshot,
            :actual_future_price, :actual_future_return, :prediction_error,
            :prediction_status
        )
        """, pred)
        conn.commit()
        return True
    except Exception as e:
        print(f"DB Error saving prediction: {e}")
        return False
    finally:
        conn.close()

def get_all_predictions() -> List[Dict[str, Any]]:
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
    SELECT p.*, n.title as news_title, n.source_name as news_source, n.event_category as news_category
    FROM predictions p
    LEFT JOIN news_articles n ON p.article_id = n.article_id
    ORDER BY p.prediction_timestamp DESC
    """)
    rows = cursor.fetchall()
    conn.close()
    return [dict(r) for r in rows]

if __name__ == "__main__":
    init_db()
    print("Database initialized at:", DB_PATH)
