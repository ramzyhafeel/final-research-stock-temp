"""Robots.txt compliance and polite domain-level rate-limiting for Sri Lankan news collection."""

from __future__ import annotations
import time
from typing import Dict
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser
import requests

USER_AGENT = "CSENewsPredictAcademicResearch/2.0 (+https://github.com/cse-newspredict/research)"
_ROBOTS_CACHE: Dict[str, RobotFileParser] = {}
_LAST_REQUEST_TS: Dict[str, float] = {}


def is_url_allowed(url: str, timeout: int = 6) -> bool:
    """Check robots.txt permission for url; defaults to True if robots.txt is absent (404)."""
    parsed = urlparse(url)
    base = f"{parsed.scheme}://{parsed.netloc}"
    if base not in _ROBOTS_CACHE:
        rp = RobotFileParser()
        robots_url = f"{base}/robots.txt"
        try:
            resp = requests.get(robots_url, headers={"User-Agent": USER_AGENT}, timeout=timeout)
            if resp.status_code == 200:
                rp.parse(resp.text.splitlines())
            else:
                rp.parse([])
        except Exception:
            rp.parse([])
        _ROBOTS_CACHE[base] = rp
    return _ROBOTS_CACHE[base].can_fetch(USER_AGENT, url)


def polite_get(url: str, min_interval_sec: float = 1.0, timeout: int = 12) -> requests.Response:
    """Rate-limited HTTP GET respecting robots.txt."""
    if not is_url_allowed(url, timeout=min(6, timeout)):
        raise PermissionError(f"Blocked by robots.txt: {url}")
    netloc = urlparse(url).netloc
    now = time.time()
    elapsed = now - _LAST_REQUEST_TS.get(netloc, 0.0)
    if elapsed < min_interval_sec:
        time.sleep(min_interval_sec - elapsed)
    resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=timeout)
    _LAST_REQUEST_TS[netloc] = time.time()
    return resp
