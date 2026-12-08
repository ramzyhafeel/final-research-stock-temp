"""
src/ml/similar_events.py
Retrieves historical analogous political events and their observed CSE stock reactions.
Matches incoming news using:
1. Event Category & Subcategory
2. Keyword & Jaccard Shingle Overlap
3. Specific Stock Reaction History
"""

import re
from pathlib import Path
from typing import List, Dict, Any, Optional
import pandas as pd
import numpy as np

WORKSPACE_DIR = Path(__file__).resolve().parent.parent.parent
IMPACT_PARQUET = WORKSPACE_DIR / "data" / "processed" / "event_stock_impact.parquet"

def find_similar_events(category: str, subcategory: str, headline: str, 
                        stock_symbol: Optional[str] = None, top_k: int = 5) -> List[Dict[str, Any]]:
    """
    Finds the most analogous historical political events in the database.
    """
    if not IMPACT_PARQUET.exists():
        return []
        
    df_impact = pd.read_parquet(IMPACT_PARQUET)
    
    # Filter by stock if specified, otherwise unique events
    if stock_symbol:
        clean_sym = stock_symbol.split(".")[0].upper()
        df_sub = df_impact[df_impact["stock_symbol"].str.upper().str.startswith(clean_sym)].copy()
        if len(df_sub) == 0:
            df_sub = df_impact.copy()
    else:
        df_sub = df_impact.copy()
        
    # Same category
    df_cat = df_sub[df_sub["event_category"] == category].copy()
    if len(df_cat) == 0:
        df_cat = df_sub.copy()
        
    # Keyword tokenization
    tokens_query = set(re.findall(r'\b[a-z]{3,}\b', headline.lower()))
    
    event_scores = []
    # Drop duplicates so each historical event appears once
    df_unique = df_cat.drop_duplicates(subset=["event_id"]).copy()
    
    for _, row in df_unique.iterrows():
        title_text = str(row.get("event_title", "")).lower()
        desc_text = str(row.get("event_description", "")).lower()
        sub_text = str(row.get("event_subcategory", "")).lower()
        
        tokens_target = set(re.findall(r'\b[a-z]{3,}\b', f"{title_text} {desc_text}"))
        
        # Jaccard word similarity
        inter = len(tokens_query.intersection(tokens_target))
        union = len(tokens_query.union(tokens_target))
        text_sim = (inter / union) if union > 0 else 0.0
        
        # Subcategory match bonus
        subcat_bonus = 0.35 if subcategory.lower() in sub_text or sub_text in subcategory.lower() else 0.0
        total_score = min(round(text_sim * 0.65 + subcat_bonus + 0.15, 2), 0.99)
        
        event_scores.append((total_score, row))
        
    # Sort descending by similarity
    event_scores.sort(key=lambda x: x[0], reverse=True)
    
    results = []
    for score, row in event_scores[:top_k]:
        results.append({
            "event_id": row["event_id"],
            "event_title": row["event_title"],
            "event_date": row["event_date"],
            "event_category": row["event_category"],
            "event_subcategory": row.get("event_subcategory", "General"),
            "similarity_score": score,
            "stock_return_1d_pct": row.get("stock_return_1d_pct", 0.0),
            "stock_return_5d_pct": row.get("stock_return_5d_pct", 0.0),
            "stock_return_21d_pct": row.get("stock_return_21d_pct", 0.0),
            "car_0_1_pct": row.get("car_0_1_pct", 0.0),
            "car_0_5_pct": row.get("car_0_5_pct", 0.0),
            "source_name": row.get("source_name", "Official Gazette"),
            "source_url": row.get("source_url", "")
        })
        
    return results
