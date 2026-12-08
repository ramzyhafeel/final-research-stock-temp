"""
scripts/inspect_raw_stock_file.py
Extracts sample rows and examines schemas of raw stock price files and market indices.
"""

import os
import zipfile
from pathlib import Path
import pandas as pd

WORKSPACE_DIR = Path(__file__).resolve().parent.parent
STOCK_DATA_DIR = WORKSPACE_DIR / "stock-data"
INTERIM_DIR = WORKSPACE_DIR / "data" / "interim"

os.makedirs(INTERIM_DIR, exist_ok=True)

def inspect_market_indices():
    indices_file = STOCK_DATA_DIR / "07Market Indices - Daily.xls"
    if indices_file.exists():
        print("\n--- Inspecting 07Market Indices - Daily.xls ---")
        try:
            # Try reading using calamine or xlrd
            df = pd.read_excel(indices_file, nrows=10)
            print("Successfully read 07Market Indices - Daily.xls:")
            print("Columns:", list(df.columns))
            print("Shape:", df.shape)
            print(df.head(3))
        except Exception as e:
            print(f"Error reading {indices_file}: {e}")

def inspect_zip_samples():
    print("\n--- Inspecting Zip Archives Samples ---")
    zips = [
        ("31Daily Shares Price List -2001-2010.zip", "2005 data.xls"),
        ("32Daily Shares Price List -2011-2020.zip", "2015 Data .xlsx"),
        ("33Daily Shares Price List -2021-2025.zip", "2023 Data.csv"),
        ("33Daily Shares Price List -2021-2025.zip", "2024 Data.xls")
    ]
    for zname, target_file in zips:
        zpath = STOCK_DATA_DIR / zname
        if zpath.exists():
            with zipfile.ZipFile(zpath, 'r') as zf:
                matching = [name for name in zf.namelist() if target_file.lower() in name.lower()]
                if matching:
                    extracted_path = zf.extract(matching[0], INTERIM_DIR / "sample_extracts")
                    print(f"\nExtracted {matching[0]} from {zname}:")
                    try:
                        if extracted_path.endswith('.csv'):
                            df = pd.read_csv(extracted_path, nrows=5, low_memory=False)
                        else:
                            df = pd.read_excel(extracted_path, nrows=5)
                        print("Columns:", list(df.columns))
                        print("First row:")
                        print(df.iloc[0].to_dict())
                    except Exception as e:
                        print(f"Error reading {matching[0]}: {e}")

if __name__ == "__main__":
    inspect_market_indices()
    inspect_zip_samples()
