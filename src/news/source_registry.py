"""
src/news/source_registry.py
Manages the registry of verified original Sri Lankan news publishers and official sources.
Includes Daily Mirror, Daily FT, Ada Derana, EconomyNext, Newsfirst, CBSL, Election Commission, and News.lk.
"""

from typing import List, Dict, Any
from dataclasses import dataclass, asdict

@dataclass
class NewsSource:
    source_id: str
    source_name: str
    website_url: str
    collection_method: str  # "rss", "scrape", "official_api"
    feed_or_listing_url: str
    enabled_status: bool
    access_permission_status: str  # "Permitted Public RSS", "Public Media Release", "Permitted Direct Listing"
    supported_language: str
    category_hint: str
    notes: str

DEFAULT_SOURCES: List[NewsSource] = [
    NewsSource(
        source_id="daily_mirror",
        source_name="Daily Mirror Sri Lanka",
        website_url="https://www.dailymirror.lk/",
        collection_method="rss",
        feed_or_listing_url="https://www.dailymirror.lk/RSS_Feeds/breaking-news",
        enabled_status=True,
        access_permission_status="Permitted Public RSS",
        supported_language="English",
        category_hint="general",
        notes="Leading Sri Lankan English daily newspaper covering political, economic and legal breaking news."
    ),
    NewsSource(
        source_id="daily_ft",
        source_name="Daily FT (Financial Times Sri Lanka)",
        website_url="https://www.ft.lk/",
        collection_method="rss",
        feed_or_listing_url="https://www.ft.lk/rss",
        enabled_status=True,
        access_permission_status="Permitted Public RSS",
        supported_language="English",
        category_hint="economy",
        notes="Sri Lanka's daily financial and business paper covering fiscal policy, tax legislation and CSE analysis."
    ),
    NewsSource(
        source_id="adaderana",
        source_name="Ada Derana 24x7",
        website_url="http://www.adaderana.lk/",
        collection_method="rss",
        feed_or_listing_url="http://www.adaderana.lk/rss.php",
        enabled_status=True,
        access_permission_status="Permitted Public RSS",
        supported_language="English",
        category_hint="general",
        notes="Major national news network with comprehensive court, political arrest, and election reporting."
    ),
    NewsSource(
        source_id="economynext",
        source_name="EconomyNext Sri Lanka",
        website_url="https://economynext.com/",
        collection_method="rss",
        feed_or_listing_url="https://economynext.com/feed/",
        enabled_status=True,
        access_permission_status="Permitted Public RSS",
        supported_language="English",
        category_hint="economy",
        notes="Specialized economic and financial journalism covering sovereign debt, CBSL policy, and markets."
    ),
    NewsSource(
        source_id="newsfirst",
        source_name="Newsfirst Sri Lanka",
        website_url="https://www.newsfirst.lk/",
        collection_method="rss",
        feed_or_listing_url="https://www.newsfirst.lk/feed/",
        enabled_status=True,
        access_permission_status="Permitted Public RSS",
        supported_language="English",
        category_hint="general",
        notes="MTV/MBC media network coverage of national governance, parliament and political arrests."
    ),
    NewsSource(
        source_id="cbsl_press",
        source_name="Central Bank of Sri Lanka (Press Releases)",
        website_url="https://www.cbsl.gov.lk/",
        collection_method="scrape",
        feed_or_listing_url="https://www.cbsl.gov.lk/en/press/press-releases",
        enabled_status=True,
        access_permission_status="Public Media Release",
        supported_language="English",
        category_hint="policy",
        notes="Official monetary policy statements, statutory reserve ratios, policy rate announcements."
    ),
    NewsSource(
        source_id="election_commission",
        source_name="Election Commission of Sri Lanka",
        website_url="https://elections.gov.lk/",
        collection_method="scrape",
        feed_or_listing_url="https://elections.gov.lk/web/en/category/notices/",
        enabled_status=True,
        access_permission_status="Public Media Release",
        supported_language="English",
        category_hint="election",
        notes="Official gazettes on election schedules, nominations, declarations, and polling results."
    ),
    NewsSource(
        source_id="government_news_portal",
        source_name="Government News Portal (News.lk)",
        website_url="https://www.news.lk/",
        collection_method="rss",
        feed_or_listing_url="https://www.news.lk/news?format=feed&type=rss",
        enabled_status=True,
        access_permission_status="Permitted Public RSS",
        supported_language="English",
        category_hint="policy",
        notes="Official Government Information Department announcements and cabinet decisions."
    )
]

def get_registered_sources() -> List[Dict[str, Any]]:
    return [asdict(s) for s in DEFAULT_SOURCES]
