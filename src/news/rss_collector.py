"""
src/news/rss_collector.py
Collects live news articles from verified publisher-provided RSS feeds in Sri Lanka.
Sources: Daily Mirror, Daily FT, Ada Derana, EconomyNext, Newsfirst, Government News Portal (News.lk).
"""

import hashlib
import time
import sys
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any
from dateutil import parser as date_parser
import requests
import feedparser

WORKSPACE_DIR = Path(__file__).resolve().parent.parent.parent
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

from src.news.source_registry import DEFAULT_SOURCES
from src.news.news_classifier import classify_news_text
from src.news.news_deduplication import deduplicate_articles
from src.news.robots_guard import polite_get, USER_AGENT
from src.database import insert_or_update_article

def fetch_rss_feed(source: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Fetches articles from a single RSS source with robots.txt check and rate limiting."""
    feed_url = source["feed_or_listing_url"]
    source_name = source["source_name"]
    articles = []
    
    try:
        resp = polite_get(feed_url, min_interval_sec=1.0, timeout=12)
        if resp.status_code != 200:
            print(f"[{source_name}] Failed HTTP {resp.status_code} for {feed_url}")
            return []
            
        feed = feedparser.parse(resp.content)
        for entry in feed.entries:
            title = entry.get("title", "").strip()
            if not title:
                continue
                
            summary = entry.get("summary", entry.get("description", "")).strip()
            # Strip simple HTML tags from summary
            import re
            clean_summary = re.sub(r'<[^>]+>', '', summary).strip()
            
            link = entry.get("link", "").strip()
            if not link:
                continue
                
            # Parse publication timestamp
            pub_date = entry.get("published", entry.get("pubDate", entry.get("updated", None)))
            if pub_date:
                try:
                    dt = date_parser.parse(pub_date)
                    dt_str = dt.strftime("%Y-%m-%d %H:%M:%S")
                except Exception:
                    dt_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            else:
                dt_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                
            now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            article_id = "ART-" + hashlib.sha256(link.encode('utf-8')).hexdigest()[:12].upper()
            
            # Classify using two-stage classifier
            cat, subcat, score = classify_news_text(title, clean_summary)
            
            articles.append({
                "article_id": article_id,
                "title": title,
                "description": clean_summary,
                "source_name": source_name,
                "article_url": link,
                "published_at": dt_str,
                "first_seen_at": now_str,
                "fetched_at": now_str,
                "language": "English",
                "event_category": cat,
                "event_subcategory": subcat,
                "classification_score": score,
                "event_cluster_id": None,
                "article_status": "ACTIVE"
            })
            
        print(f"[{source_name}] Successfully retrieved {len(articles)} articles from RSS.")
    except Exception as e:
        print(f"[{source_name}] Error fetching RSS feed: {e}")
        
    return articles

def collect_all_rss_news() -> List[Dict[str, Any]]:
    """Iterates through all registered RSS sources and ingests into DB."""
    all_articles = []
    for s in DEFAULT_SOURCES:
        if s.collection_method == "rss" and s.enabled_status:
            source_dict = s.__dict__ if hasattr(s, '__dict__') else s
            arts = fetch_rss_feed(source_dict)
            all_articles.extend(arts)
            
    # Deduplicate and cluster
    if all_articles:
        all_articles = deduplicate_articles(all_articles)
        for a in all_articles:
            insert_or_update_article(a)
            
    print(f"Total RSS articles collected & persisted: {len(all_articles)}")
    return all_articles

if __name__ == "__main__":
    from src.database import init_db
    init_db()
    collect_all_rss_news()
