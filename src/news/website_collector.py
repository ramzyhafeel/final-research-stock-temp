"""
src/news/website_collector.py
Permitted extraction adapters for institutional portals:
1. Central Bank of Sri Lanka (CBSL Press Releases)
2. Election Commission of Sri Lanka (Official Notices)
"""

import hashlib
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any
from dateutil import parser as date_parser
import requests
from bs4 import BeautifulSoup

WORKSPACE_DIR = Path(__file__).resolve().parent.parent.parent
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

from src.news.news_classifier import classify_news_text
from src.news.news_deduplication import deduplicate_articles
from src.news.robots_guard import polite_get, USER_AGENT
from src.database import insert_or_update_article

def collect_cbsl_press_releases() -> List[Dict[str, Any]]:
    """Scrapes public press release listings from CBSL official site (robots.txt compliant)."""
    url = "https://www.cbsl.gov.lk/en/press/press-releases"
    articles = []
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    try:
        resp = polite_get(url, min_interval_sec=1.5, timeout=15)
        if resp.status_code == 200:
            soup = BeautifulSoup(resp.content, "html.parser")
            rows = soup.find_all("tr")
            for tr in rows:
                tds = tr.find_all("td")
                if len(tds) >= 2:
                    date_text = tds[0].get_text(strip=True)
                    link_elem = tds[1].find("a")
                    if link_elem:
                        title = link_elem.get_text(strip=True)
                        href = link_elem.get("href", "")
                        if not href.startswith("http"):
                            href = "https://www.cbsl.gov.lk" + href
                        
                        try:
                            dt = date_parser.parse(date_text)
                            dt_str = dt.strftime("%Y-%m-%d %H:%M:%S")
                        except Exception:
                            dt_str = now_str
                            
                        cat, subcat, score = classify_news_text(title, "CBSL Official Monetary & Economic Press Release")
                        # High confidence for CBSL official releases
                        cat = "GOVERNMENT_POLICY"
                        score = max(score, 0.95)
                        
                        art_id = "ART-" + hashlib.sha256(href.encode('utf-8')).hexdigest()[:12].upper()
                        articles.append({
                            "article_id": art_id,
                            "title": title,
                            "description": f"CBSL Official Press Release: {title}",
                            "source_name": "Central Bank of Sri Lanka",
                            "article_url": href,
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
            print(f"[CBSL] Retrieved {len(articles)} public press releases.")
    except Exception as e:
        print(f"[CBSL] Error scraping press releases: {e}")
        
    return articles

def collect_election_commission_notices() -> List[Dict[str, Any]]:
    """Scrapes election notices from Election Commission of Sri Lanka (robots.txt compliant)."""
    url = "https://elections.gov.lk/web/en/category/notices/"
    articles = []
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    try:
        resp = polite_get(url, min_interval_sec=1.5, timeout=15)
        if resp.status_code == 200:
            soup = BeautifulSoup(resp.content, "html.parser")
            items = soup.find_all(["article", "div", "li"], class_=re.compile(r'(notice|post|item)', re.I))
            for item in items[:15]:
                link_elem = item.find("a")
                if link_elem and link_elem.get_text(strip=True):
                    title = link_elem.get_text(strip=True)
                    href = link_elem.get("href", "")
                    if href and not href.startswith("http"):
                        href = "https://elections.gov.lk" + href
                    if not href or len(title) < 10:
                        continue
                        
                    art_id = "ART-" + hashlib.sha256(href.encode('utf-8')).hexdigest()[:12].upper()
                    articles.append({
                        "article_id": art_id,
                        "title": title,
                        "description": f"Election Commission Notice: {title}",
                        "source_name": "Election Commission of Sri Lanka",
                        "article_url": href,
                        "published_at": now_str,
                        "first_seen_at": now_str,
                        "fetched_at": now_str,
                        "language": "English",
                        "event_category": "ELECTION",
                        "event_subcategory": "Official Gazette & Polling Schedule",
                        "classification_score": 0.95,
                        "event_cluster_id": None,
                        "article_status": "ACTIVE"
                    })
            print(f"[Election Commission] Retrieved {len(articles)} public notices.")
    except Exception as e:
        print(f"[Election Commission] Error scraping notices: {e}")
        
    return articles

def collect_all_institutional_news() -> List[Dict[str, Any]]:
    cbsl = collect_cbsl_press_releases()
    ec = collect_election_commission_notices()
    combined = cbsl + ec
    if combined:
        combined = deduplicate_articles(combined)
        for a in combined:
            insert_or_update_article(a)
    return combined

if __name__ == "__main__":
    from src.database import init_db
    init_db()
    collect_all_institutional_news()
