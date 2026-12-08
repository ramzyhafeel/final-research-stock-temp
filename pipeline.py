"""
pipeline.py
Master Reproducible Research & Engineering Pipeline for CSE NewsPredict.
CLI interface supporting individual steps or full end-to-end execution:
  python pipeline.py --step all
  python pipeline.py --step [audit|preprocess|align|event_study|select_stocks|news|features|train|master_excel]
"""

import sys
import argparse
import time
from datetime import datetime

def run_step(step_name: str):
    print(f"\n========================================================")
    print(f"  [PIPELINE] Executing Step: {step_name.upper()} at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"========================================================\n")
    t0 = time.time()

    if step_name == "audit":
        from scripts.data_audit import main as run_audit
        run_audit()
    elif step_name == "indices":
        from scripts.extract_indices import parse_market_indices
        parse_market_indices()
    elif step_name == "events":
        from src.event_preprocessing import clean_events
        clean_events()
    elif step_name == "stocks":
        from src.stock_preprocessing import run_stock_preprocessing
        run_stock_preprocessing()
    elif step_name == "preprocess":
        from scripts.extract_indices import parse_market_indices
        from src.event_preprocessing import clean_events
        from src.stock_preprocessing import run_stock_preprocessing
        parse_market_indices()
        clean_events()
        run_stock_preprocessing()
    elif step_name == "align":
        from src.event_alignment import align_events_with_calendar
        align_events_with_calendar()
    elif step_name == "event_study":
        from src.event_study import run_event_study
        run_event_study()
    elif step_name == "select_stocks":
        from src.stock_selection import select_top_20_stocks
        select_top_20_stocks()
    elif step_name == "news":
        from src.news.news_pipeline import run_news_collection_pipeline
        run_news_collection_pipeline()
    elif step_name == "features":
        from src.ml.feature_engineering import build_features_matrix
        build_features_matrix()
    elif step_name == "train":
        from src.ml.model_training import train_all_models
        train_all_models()
    elif step_name == "master_excel":
        from scripts.create_master_excel import generate_master_excel
        generate_master_excel()
    elif step_name == "all":
        # Full end-to-end execution
        from scripts.data_audit import main as run_audit
        from scripts.extract_indices import parse_market_indices
        from src.event_preprocessing import clean_events
        from src.stock_preprocessing import run_stock_preprocessing
        from src.event_alignment import align_events_with_calendar
        from src.event_study import run_event_study
        from src.stock_selection import select_top_20_stocks
        from src.news.news_pipeline import run_news_collection_pipeline
        from src.ml.feature_engineering import build_features_matrix
        from src.ml.model_training import train_all_models
        from scripts.create_master_excel import generate_master_excel
        
        print("Starting Complete End-to-End CSE NewsPredict Research Pipeline...")
        run_audit()
        parse_market_indices()
        clean_events()
        run_stock_preprocessing()
        align_events_with_calendar()
        run_event_study()
        select_top_20_stocks()
        run_news_collection_pipeline()
        build_features_matrix()
        train_all_models()
        generate_master_excel()
        print("\nAll pipeline steps completed successfully!")
    else:
        print(f"Unknown step: {step_name}")
        sys.exit(1)

    print(f"\nStep '{step_name}' finished in {time.time()-t0:.2f}s.\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CSE NewsPredict Master Pipeline")
    parser.add_argument("--step", type=str, default="all",
                        choices=["audit", "indices", "events", "stocks", "preprocess", "align",
                                 "event_study", "select_stocks", "news", "features", "train", "master_excel", "all"],
                        help="Pipeline stage to execute (default: all)")
    args = parser.parse_args()
    run_step(args.step)
