"""
src/news/news_scheduler.py
Background scheduler for periodic Sri Lankan news collection.
Runs periodically at a configurable interval (default: 15 minutes).
"""

import time
import argparse
from datetime import datetime
from src.news.news_pipeline import run_news_collection_pipeline

def start_scheduler(interval_minutes: int = 15):
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Starting CSE NewsPredict Scheduler (Interval: {interval_minutes} min)...")
    print("Press Ctrl+C to terminate the scheduler process.\n")
    
    while True:
        try:
            print(f"\n--- [Scheduler] Executing collection cycle at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ---")
            summary = run_news_collection_pipeline()
            print(f"Cycle summary: {summary}")
        except Exception as e:
            print(f"[Scheduler Error] Exception during news cycle: {e}")
            
        print(f"Sleeping for {interval_minutes} minutes...")
        time.sleep(interval_minutes * 60)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CSE NewsPredict News Scheduler")
    parser.add_argument("--interval", type=int, default=15, help="Collection interval in minutes (default: 15)")
    args = parser.parse_args()
    start_scheduler(args.interval)
