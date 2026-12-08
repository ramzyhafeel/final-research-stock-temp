# Phase 12 Gate Report: Sri Lankan News Engine & Rules-Based NLP

**Status**: **PASSED**  
**Date**: 2026-11-26

## 1. What Was Done
- Fixed critical substring false-positive bugs in `src/news/news_classifier.py` (where `"mp"` inside `"improves"` misclassified an air-quality headline as `POLITICAL_ARREST`) by replacing substring checks with compiled word-boundary (`\b...\b`) regexes.
- Added `src/news/robots_guard.py` enforcing `robots.txt` compliance (`urllib.robotparser`) and domain-level rate limiting (`1.0–1.5s`) across `src/news/rss_collector.py` and `src/news/website_collector.py`.
- Executed a live collection cycle (`src/news/news_pipeline.py`), reclassified all `42` real cached articles in `data/news_cache/cse_newspredict.db`, and evaluated the rules-based classifier on the `142` verified historical Sri Lankan event descriptions.

## 2. Key Verified Numbers
- **Real Cached Articles (`42`)**: `39 OTHER`, `3 GOVERNMENT_POLICY` (`0` false-positive `POLITICAL_ARREST` on non-political headlines). `25` live articles fetched from `Ada Derana 24x7`; `EconomyNext`/`Newsfirst` returned `HTTP 403` and `Daily Mirror`/`Daily FT` returned empty RSS feeds (reported transparently).
- **Rules-Based Evaluation on `142` Real Historical Events** (zero supervised training):
  - Overall Accuracy = `87.3%`, Weighted F1 = `0.90` (`ELECTION F1 = 0.94`, `POLITICAL_ARREST F1 = 0.91`, `GOVERNMENT_POLICY F1 = 0.87`).
- **Disclosure**: No supervised TF-IDF/LR/SVM training is claimed because real labeled live news article text corpus is not available; historical events have no full-text articles, so the ML stock forecasting model uses structured category/stage/recency features only.

## 3. Output Artifacts
- `src/news/robots_guard.py`, `src/news/news_classifier.py`, `src/news/rss_collector.py`, `src/news/website_collector.py`
- `reports/News_Source_Verification.xlsx`, `reports/v2_phase12_news.json`

## 4. Gate 12 Checks
- [x] `robots.txt` compliance and rate limiting active; zero synthetic articles.
- [x] Substring false-positive bug fixed and verified on all `42` cached articles.
- [x] Honest rules-based evaluation reported without false supervised-ML claims.

**Gate 12 Verdict**: **PASS** -> Proceed to Phase 13 (20 Publication-Grade Charts & Registry Consistency).
