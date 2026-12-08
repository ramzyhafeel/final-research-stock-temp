"""
src/news/news_deduplication.py
Deduplication and clustering of incoming news articles across multiple Sri Lankan media outlets.
Prevents multiple reports of the same event from triggering duplicate event shocks.
"""

import re
from typing import List, Dict, Any, Set

def normalize_title(title: str) -> str:
    """Normalize headline: lowercase, remove punctuation and common stopwords."""
    t = title.lower()
    t = re.sub(r'[^a-z0-9\s]', ' ', t)
    stopwords = {"the", "a", "an", "in", "on", "at", "to", "for", "of", "and", "or", "by", "with", "from", "sri", "lanka", "lankan"}
    words = [w for w in t.split() if w and w not in stopwords and len(w) > 2]
    return " ".join(words)

def generate_shingles(text: str) -> Set[str]:
    """Generates both unigrams and bigrams for robust headline similarity."""
    words = text.split()
    tokens = set(words)
    if len(words) >= 2:
        for i in range(len(words) - 1):
            tokens.add(f"{words[i]} {words[i+1]}")
    return tokens

def jaccard_similarity(s1: Set[str], s2: Set[str]) -> float:
    if not s1 or not s2:
        return 0.0
    intersection = len(s1.intersection(s2))
    union = len(s1.union(s2))
    return intersection / union if union > 0 else 0.0

def deduplicate_articles(articles: List[Dict[str, Any]], similarity_threshold: float = 0.30) -> List[Dict[str, Any]]:
    """
    Groups similar articles into clusters.
    Assigns 'event_cluster_id' to each article.
    """
    clusters = []
    shingle_cache = []
    
    for art in articles:
        norm = normalize_title(art.get("title", ""))
        shingles = generate_shingles(norm)
        
        assigned_cluster = None
        for cid, (rep_norm, rep_shingles) in enumerate(shingle_cache):
            sim = jaccard_similarity(shingles, rep_shingles)
            if sim >= similarity_threshold:
                assigned_cluster = f"CLUSTER-{cid:04d}"
                break
                
        if assigned_cluster is None:
            new_cid = len(clusters)
            assigned_cluster = f"CLUSTER-{new_cid:04d}"
            shingle_cache.append((norm, shingles))
            clusters.append(assigned_cluster)
            
        art["event_cluster_id"] = assigned_cluster
        
    return articles
