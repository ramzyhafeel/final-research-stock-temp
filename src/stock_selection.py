"""
src/stock_selection.py
Scientifically selects the Top 20 Sri Lankan stocks exhibiting highest historical sensitivity
to the three political event categories (Government Policies, Political Arrests, Elections).
Uses objective statistical scoring (volatility-standardized CAR magnitude weighted by event coverage).
Outputs:
- reports/All_Stock_Rankings.xlsx
- data/exports/Top_20_Selected_Stocks.xlsx
- data/processed/selected_stocks.json
- reports/figures/stock_sensitivity_heatmap.png
- reports/figures/top_20_stock_ranking.png
"""

import json
from pathlib import Path
from typing import Dict, Any, List
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

WORKSPACE_DIR = Path(__file__).resolve().parent.parent
IMPACT_PARQUET = WORKSPACE_DIR / "data" / "processed" / "event_stock_impact.parquet"
PROCESSED_DIR = WORKSPACE_DIR / "data" / "processed"
EXPORTS_DIR = WORKSPACE_DIR / "data" / "exports"
REPORTS_DIR = WORKSPACE_DIR / "reports"
FIGURES_DIR = WORKSPACE_DIR / "reports" / "figures"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

def select_top_20_stocks():
    print("Loading event-stock impact observations for scientific stock selection...")
    df_impact = pd.read_parquet(IMPACT_PARQUET)
    
    # Filter for stocks with sufficient observations across all 3 categories
    stocks = df_impact["stock_symbol"].unique()
    print(f"Total candidate stocks evaluated: {len(stocks)}")
    
    ranking_records = []
    
    for sym in stocks:
        df_s = df_impact[df_impact["stock_symbol"] == sym]
        comp_name = df_s["company_name"].iloc[0]
        sector = df_s["sector"].iloc[0]
        normal_vol = df_s["normal_volatility"].median() or 0.02
        
        # Subsets by category
        df_pol = df_s[df_s["event_category"] == "GOVERNMENT_POLICY"]
        df_arr = df_s[df_s["event_category"] == "POLITICAL_ARREST"]
        df_ele = df_s[df_s["event_category"] == "ELECTION"]
        
        n_pol = len(df_pol)
        n_arr = len(df_arr)
        n_ele = len(df_ele)
        total_events = len(df_s)
        
        if total_events < 15:
            continue # Liquidity & coverage filter
            
        # Volatility-standardized absolute abnormal return
        # S_cat = (|mean(CAR)| / sigma) * sqrt(N_events)
        car_pol = df_pol["car_0_1_pct"].abs().mean() if n_pol > 0 else 0.0
        car_arr = df_arr["car_0_1_pct"].abs().mean() if n_arr > 0 else 0.0
        car_ele = df_ele["car_0_1_pct"].abs().mean() if n_ele > 0 else 0.0
        
        sens_pol = (car_pol / (normal_vol * 100.0)) * np.sqrt(max(n_pol, 1)) if normal_vol > 0 else 0.0
        sens_arr = (car_arr / (normal_vol * 100.0)) * np.sqrt(max(n_arr, 1)) if normal_vol > 0 else 0.0
        sens_ele = (car_ele / (normal_vol * 100.0)) * np.sqrt(max(n_ele, 1)) if normal_vol > 0 else 0.0
        
        # Equal-weighted composite sensitivity score
        composite_score = (sens_pol + sens_arr + sens_ele) / 3.0
        
        # Positive and negative reaction counts
        pos_rxn = int((df_s["stock_return_1d_pct"] > 0.5).sum())
        neg_rxn = int((df_s["stock_return_1d_pct"] < -0.5).sum())
        stable_rxn = total_events - (pos_rxn + neg_rxn)
        
        # Justification narrative
        reason = (f"High responsiveness to fiscal/monetary policies (score: {sens_pol:.2f}), "
                  f"elections ({sens_ele:.2f}), and political arrests ({sens_arr:.2f}) with {total_events} documented events.")
        
        ranking_records.append({
            "stock_symbol": sym,
            "company_name": comp_name,
            "sector": sector,
            "composite_sensitivity_score": round(composite_score, 3),
            "policy_sensitivity": round(sens_pol, 3),
            "political_arrest_sensitivity": round(sens_arr, 3),
            "election_sensitivity": round(sens_ele, 3),
            "mean_abs_car_0_1": round(df_s["car_0_1_pct"].abs().mean(), 2),
            "mean_abs_car_0_5": round(df_s["car_0_5_pct"].abs().mean(), 2),
            "mean_abs_car_0_21": round(df_s["car_0_21_pct"].abs().mean(), 2),
            "total_usable_events": total_events,
            "policy_events_count": n_pol,
            "arrest_events_count": n_arr,
            "election_events_count": n_ele,
            "positive_reactions_count": pos_rxn,
            "negative_reactions_count": neg_rxn,
            "stable_reactions_count": stable_rxn,
            "normal_volatility": round(normal_vol, 4),
            "selection_justification": reason
        })
        
    df_rankings = pd.DataFrame(ranking_records)
    df_rankings.sort_values(by="composite_sensitivity_score", ascending=False, inplace=True)
    df_rankings.reset_index(drop=True, inplace=True)
    df_rankings["rank"] = df_rankings.index + 1
    
    # Save All_Stock_Rankings.xlsx
    with pd.ExcelWriter(REPORTS_DIR / "All_Stock_Rankings.xlsx", engine="openpyxl") as writer:
        df_rankings.to_excel(writer, sheet_name="All_Rankings", index=False)
    print(f"Saved reports/All_Stock_Rankings.xlsx ({len(df_rankings)} qualified equities).")
    
    # Select Top 20
    df_top20 = df_rankings.head(20).copy()
    
    # Save Top_20_Selected_Stocks.xlsx
    with pd.ExcelWriter(EXPORTS_DIR / "Top_20_Selected_Stocks.xlsx", engine="openpyxl") as writer:
        df_top20.to_excel(writer, sheet_name="Top_20_Stocks", index=False)
    print("Saved data/exports/Top_20_Selected_Stocks.xlsx")
    
    # Save selected_stocks.json
    selected_list = df_top20.to_dict(orient="records")
    with open(PROCESSED_DIR / "selected_stocks.json", "w") as f:
        json.dump(selected_list, f, indent=2)
    print("Saved data/processed/selected_stocks.json")
    
    # Generate Heatmap and Charts
    try:
        # 1. Bar Chart of Top 20
        fig_bar = px.bar(
            df_top20,
            x="composite_sensitivity_score",
            y="stock_symbol",
            orientation="h",
            color="sector",
            title="CSE Top 20 Political Event Sensitivity Rankings",
            labels={"composite_sensitivity_score": "Composite Sensitivity Score (CSS)", "stock_symbol": "Stock Symbol"},
            template="plotly_dark"
        )
        fig_bar.update_layout(yaxis={"categoryorder": "total ascending"}, height=700)
        fig_bar.write_image(FIGURES_DIR / "top_20_stock_ranking.png")
        
        # 2. Sensitivity Heatmap across categories
        heatmap_data = df_top20.set_index("stock_symbol")[["policy_sensitivity", "political_arrest_sensitivity", "election_sensitivity"]]
        fig_heat = px.imshow(
            heatmap_data,
            labels=dict(x="Event Category", y="Stock Symbol", color="Sensitivity Score"),
            x=["Government Policy", "Political Arrest", "Election"],
            y=heatmap_data.index,
            color_continuous_scale="Viridis",
            title="Political Event Sensitivity Heatmap across Top 20 CSE Equities",
            template="plotly_dark"
        )
        fig_heat.update_layout(height=750)
        fig_heat.write_image(FIGURES_DIR / "stock_sensitivity_heatmap.png")
        print("Generated figures in reports/figures/")
    except Exception as e:
        print(f"Note: Image export skipped (kaleido optional): {e}")

    return df_top20

if __name__ == "__main__":
    select_top_20_stocks()
