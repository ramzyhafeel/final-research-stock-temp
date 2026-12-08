"""
scripts/data_audit.py
Performs comprehensive data audit and inventory across raw stock and event datasets.
Outputs:
- reports/Data_Audit.xlsx
- reports/Dataset_Inventory.xlsx
- reports/Data_Quality_Report.xlsx
- reports/dataset_summary.json
"""

import os
import sys
import json
import zipfile
from datetime import datetime
from pathlib import Path
import pandas as pd
import numpy as np

WORKSPACE_DIR = Path(__file__).resolve().parent.parent
STOCK_DATA_DIR = WORKSPACE_DIR / "stock-data"
EVENTS_DATA_DIR = WORKSPACE_DIR / "events-data"
REPORTS_DIR = WORKSPACE_DIR / "reports"

os.makedirs(REPORTS_DIR, exist_ok=True)

def audit_file_inventory():
    records = []
    
    # Audit events-data
    if EVENTS_DATA_DIR.exists():
        for f in EVENTS_DATA_DIR.iterdir():
            if f.is_file():
                stat = f.stat()
                records.append({
                    "Directory": "events-data",
                    "Filename": f.name,
                    "Extension": f.suffix.lower(),
                    "Size_Bytes": stat.st_size,
                    "Size_MB": round(stat.st_size / (1024 * 1024), 3),
                    "Category": "Political Events",
                    "Last_Modified": datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S")
                })

    # Audit stock-data
    if STOCK_DATA_DIR.exists():
        for f in STOCK_DATA_DIR.iterdir():
            stat = f.stat()
            if f.is_file():
                is_zip = f.suffix.lower() == ".zip"
                cat = "Daily Price Archive" if is_zip and "Daily" in f.name else (
                    "Market Indices" if "Indices" in f.name else (
                        "Corporate Actions" if any(w in f.name for w in ["Dividends", "Splits", "Bonus", "Rights", "Listings"]) else "Market Statistics"
                    )
                )
                records.append({
                    "Directory": "stock-data",
                    "Filename": f.name,
                    "Extension": f.suffix.lower(),
                    "Size_Bytes": stat.st_size,
                    "Size_MB": round(stat.st_size / (1024 * 1024), 3),
                    "Category": cat,
                    "Last_Modified": datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S")
                })
                
    df_inv = pd.DataFrame(records)
    return df_inv

def audit_events():
    events_summary = {}
    event_details = []
    
    # 1. Master_Events.csv
    master_csv = EVENTS_DATA_DIR / "Master_Events.csv"
    if master_csv.exists():
        df_master = pd.read_csv(master_csv, low_memory=False)
        events_summary["master_events_count"] = len(df_master)
        events_summary["master_events_columns"] = list(df_master.columns)
        
        # Check event categories
        cat_col = None
        for col in ["Event_Category", "event_category", "Category", "Policy_Type"]:
            if col in df_master.columns:
                cat_col = col
                break
        if cat_col:
            cat_counts = df_master[cat_col].value_counts().to_dict()
            events_summary["master_category_breakdown"] = {str(k): int(v) for k, v in cat_counts.items()}
            
        date_col = None
        for col in ["Primary_Event_Date", "Event_Date", "event_date", "Date"]:
            if col in df_master.columns:
                date_col = col
                break
        if date_col:
            dates = pd.to_datetime(df_master[date_col], errors="coerce").dropna()
            events_summary["master_events_min_date"] = str(dates.min().date()) if len(dates) else None
            events_summary["master_events_max_date"] = str(dates.max().date()) if len(dates) else None

        for col in df_master.columns:
            event_details.append({
                "Dataset": "Master_Events.csv",
                "Column_Name": col,
                "Non_Null_Count": int(df_master[col].notnull().sum()),
                "Null_Count": int(df_master[col].isnull().sum()),
                "Null_Percentage": round(float(df_master[col].isnull().mean()) * 100, 2),
                "Sample_Value": str(df_master[col].dropna().iloc[0]) if len(df_master[col].dropna()) > 0 else ""
            })

    # 2. Elections.csv
    el_csv = EVENTS_DATA_DIR / "Elections.csv"
    if el_csv.exists():
        df_el = pd.read_csv(el_csv, low_memory=False)
        events_summary["elections_count"] = len(df_el)
        for col in df_el.columns:
            event_details.append({
                "Dataset": "Elections.csv",
                "Column_Name": col,
                "Non_Null_Count": int(df_el[col].notnull().sum()),
                "Null_Count": int(df_el[col].isnull().sum()),
                "Null_Percentage": round(float(df_el[col].isnull().mean()) * 100, 2),
                "Sample_Value": str(df_el[col].dropna().iloc[0]) if len(df_el[col].dropna()) > 0 else ""
            })

    # 3. Government_Policies.csv
    gp_csv = EVENTS_DATA_DIR / "Government_Policies.csv"
    if gp_csv.exists():
        df_gp = pd.read_csv(gp_csv, low_memory=False)
        events_summary["government_policies_count"] = len(df_gp)
        for col in df_gp.columns:
            event_details.append({
                "Dataset": "Government_Policies.csv",
                "Column_Name": col,
                "Non_Null_Count": int(df_gp[col].notnull().sum()),
                "Null_Count": int(df_gp[col].isnull().sum()),
                "Null_Percentage": round(float(df_gp[col].isnull().mean()) * 100, 2),
                "Sample_Value": str(df_gp[col].dropna().iloc[0]) if len(df_gp[col].dropna()) > 0 else ""
            })

    # 4. Check Sri_Lanka_Events_CSE_2000_2025.xlsx sheets
    sl_xlsx = EVENTS_DATA_DIR / "Sri_Lanka_Events_CSE_2000_2025.xlsx"
    if sl_xlsx.exists():
        try:
            xl = pd.ExcelFile(sl_xlsx)
            events_summary["excel_sheets"] = xl.sheet_names
            for sheet in xl.sheet_names:
                df_sheet = pd.read_excel(sl_xlsx, sheet_name=sheet, nrows=5)
                events_summary[f"sheet_{sheet}_columns"] = list(df_sheet.columns)
        except Exception as e:
            events_summary["excel_read_error"] = str(e)

    return events_summary, pd.DataFrame(event_details)

def audit_stock_zip_archives():
    stock_zips = [
        "30Daily Shares Price List - 1991-2000.zip",
        "31Daily Shares Price List -2001-2010.zip",
        "32Daily Shares Price List -2011-2020.zip",
        "33Daily Shares Price List -2021-2025.zip"
    ]
    zip_records = []
    total_uncompressed_bytes = 0
    
    for zname in stock_zips:
        zpath = STOCK_DATA_DIR / zname
        if zpath.exists():
            with zipfile.ZipFile(zpath, 'r') as zf:
                for info in zf.infolist():
                    if not info.is_dir():
                        total_uncompressed_bytes += info.file_size
                        zip_records.append({
                            "Archive_Name": zname,
                            "Inner_Path": info.filename,
                            "Compressed_Bytes": info.compress_size,
                            "Uncompressed_Bytes": info.file_size,
                            "Uncompressed_MB": round(info.file_size / (1024 * 1024), 2),
                            "Date_Time": f"{info.date_time[0]}-{info.date_time[1]:02d}-{info.date_time[2]:02d}"
                        })
    return pd.DataFrame(zip_records), total_uncompressed_bytes

def main():
    print("Starting Comprehensive Workspace & Dataset Audit...")
    
    df_inv = audit_file_inventory()
    print(f"Audited {len(df_inv)} files across workspace.")
    
    events_summary, df_event_quality = audit_events()
    print("Audited political events datasets.")
    
    df_stock_zips, total_uncomp = audit_stock_zip_archives()
    print(f"Audited {len(df_stock_zips)} stock price files in archives ({round(total_uncomp/(1024*1024), 2)} MB uncompressed).")
    
    # Generate reports/Dataset_Inventory.xlsx
    with pd.ExcelWriter(REPORTS_DIR / "Dataset_Inventory.xlsx", engine="openpyxl") as writer:
        df_inv.to_excel(writer, sheet_name="All_Files", index=False)
        df_stock_zips.to_excel(writer, sheet_name="Stock_Price_Archives", index=False)
    print("Saved reports/Dataset_Inventory.xlsx")

    # Generate reports/Data_Quality_Report.xlsx
    with pd.ExcelWriter(REPORTS_DIR / "Data_Quality_Report.xlsx", engine="openpyxl") as writer:
        df_event_quality.to_excel(writer, sheet_name="Event_Fields_Quality", index=False)
    print("Saved reports/Data_Quality_Report.xlsx")

    # Generate reports/Data_Audit.xlsx (Combined Master Audit)
    with pd.ExcelWriter(REPORTS_DIR / "Data_Audit.xlsx", engine="openpyxl") as writer:
        df_inv.to_excel(writer, sheet_name="Inventory", index=False)
        df_stock_zips.to_excel(writer, sheet_name="Stock_Archives", index=False)
        df_event_quality.to_excel(writer, sheet_name="Event_Quality", index=False)
    print("Saved reports/Data_Audit.xlsx")

    # Summary JSON
    summary_data = {
        "timestamp": datetime.now().isoformat(),
        "total_workspace_files": len(df_inv),
        "stock_price_archive_files_count": len(df_stock_zips),
        "stock_price_uncompressed_mb": round(total_uncomp / (1024 * 1024), 2),
        "events_summary": events_summary,
        "hardware_environment": {
            "os": "Windows 11 Pro 64-bit",
            "cpu": "Intel Core i7-12700H (14 cores, 20 logical processors)",
            "ram_gb": 16.0,
            "gpu": "Intel Iris Xe Graphics (Hardware CPU acceleration active)"
        }
    }
    with open(REPORTS_DIR / "dataset_summary.json", "w") as f:
        json.dump(summary_data, f, indent=2)
    print("Saved reports/dataset_summary.json")

    print("Phase 01 Data Audit complete!")

if __name__ == "__main__":
    main()
