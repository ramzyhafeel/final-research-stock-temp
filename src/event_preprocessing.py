"""
src/event_preprocessing.py
Processes and standardizes historical Sri Lankan political events into:
- GOVERNMENT_POLICY
- POLITICAL_ARREST
- ELECTION
Outputs:
- data/processed/cleaned_political_events.parquet
- data/exports/Combined_Political_Events.xlsx
- reports/event_data_quality.xlsx
"""

import os
import re
from pathlib import Path
import pandas as pd
import numpy as np

WORKSPACE_DIR = Path(__file__).resolve().parent.parent
EVENTS_DATA_DIR = WORKSPACE_DIR / "events-data"
PROCESSED_DIR = WORKSPACE_DIR / "data" / "processed"
EXPORTS_DIR = WORKSPACE_DIR / "data" / "exports"
REPORTS_DIR = WORKSPACE_DIR / "reports"

os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(EXPORTS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

def clean_events():
    print("Loading raw political event datasets...")
    
    # 1. Load Master_Events.csv
    master_csv = EVENTS_DATA_DIR / "Master_Events.csv"
    if not master_csv.exists():
        raise FileNotFoundError(f"Missing {master_csv}")
    
    df_raw = pd.read_csv(master_csv, low_memory=False)
    print(f"Loaded Master_Events.csv with {len(df_raw)} records, columns: {len(df_raw.columns)}")

    # Map columns to unified schema
    # Detect appropriate column names
    date_col = "Primary_Event_Date" if "Primary_Event_Date" in df_raw.columns else "Event_Date"
    title_col = "Event_Name" if "Event_Name" in df_raw.columns else ("Policy_Name" if "Policy_Name" in df_raw.columns else "Title")
    desc_col = "Event_Description" if "Event_Description" in df_raw.columns else ("Policy_Summary" if "Policy_Summary" in df_raw.columns else "Description")
    
    records = []
    
    for idx, row in df_raw.iterrows():
        raw_id = str(row.get("Event_ID", f"EV-{idx:04d}"))
        raw_date = row.get(date_col, row.get("Date", None))
        
        # Determine category
        # Check raw category/type column or prefix in ID
        raw_cat = str(row.get("Event_Category", row.get("Category", row.get("Policy_Type", "")))).strip()
        raw_subcat = str(row.get("Event_Subcategory", row.get("Policy_Subcategory", row.get("Election_Type", "")))).strip()
        
        # Classification into the 3 target categories
        cat_lower = raw_cat.lower()
        id_upper = raw_id.upper()
        
        if "policy" in cat_lower or "budget" in cat_lower or "tax" in cat_lower or "fiscal" in cat_lower or "monetary" in cat_lower or id_upper.startswith("GP"):
            category = "GOVERNMENT_POLICY"
        elif "arrest" in cat_lower or "remand" in cat_lower or "detention" in cat_lower or "court" in cat_lower or id_upper.startswith("PA"):
            category = "POLITICAL_ARREST"
        elif "elect" in cat_lower or "parliament" in cat_lower or "presidential" in cat_lower or "vote" in cat_lower or id_upper.startswith("EL"):
            category = "ELECTION"
        else:
            # Check title/description content
            text_context = f"{row.get(title_col, '')} {row.get(desc_col, '')}".lower()
            if any(w in text_context for w in ["election", "parliamentary", "presidential", "polls", "ballot"]):
                category = "ELECTION"
            elif any(w in text_context for w in ["arrest", "remanded", "cid", "court", "fcid", "detained"]):
                category = "POLITICAL_ARREST"
            elif any(w in text_context for w in ["tax", "duty", "budget", "gazette", "tariff", "cbsl", "policy", "interest rate"]):
                category = "GOVERNMENT_POLICY"
            else:
                category = "GOVERNMENT_POLICY"  # default fallback for institutional policy decisions
                
        # Subcategory refinement
        subcategory = raw_subcat if raw_subcat and raw_subcat.lower() != "nan" else "General"
        if category == "GOVERNMENT_POLICY" and subcategory == "General":
            t_low = f"{row.get(title_col, '')}".lower()
            if "tax" in t_low or "levy" in t_low or "vat" in t_low:
                subcategory = "Tax Policy & Surcharges"
            elif "budget" in t_low:
                subcategory = "National Budget & Fiscal Strategy"
            elif "rate" in t_low or "monetary" in t_low:
                subcategory = "Monetary Policy & Interest Rates"
            elif "import" in t_low or "export" in t_low or "trade" in t_low:
                subcategory = "Trade & Import/Export Regulations"
            else:
                subcategory = "Regulatory & Sector Policy"
        elif category == "POLITICAL_ARREST" and subcategory == "General":
            t_low = f"{row.get(title_col, '')}".lower()
            if "minister" in t_low or "mp" in t_low or "parliamentarian" in t_low:
                subcategory = "Arrest of Ministerial / MP Figures"
            elif "remand" in t_low:
                subcategory = "Judicial Remand & Custody Extension"
            elif "court" in t_low or "bail" in t_low or "verdict" in t_low:
                subcategory = "Judicial Rulings & Bail Orders"
            else:
                subcategory = "State Official & Opposition Inquiries"
        elif category == "ELECTION" and subcategory == "General":
            t_low = f"{row.get(title_col, '')}".lower()
            if "presidential" in t_low:
                subcategory = "Presidential Election"
            elif "parliamentary" in t_low or "general election" in t_low:
                subcategory = "Parliamentary General Election"
            elif "local" in t_low or "provincial" in t_low:
                subcategory = "Provincial & Local Government Election"
            elif "dissol" in t_low:
                subcategory = "Parliamentary Dissolution & Schedule"
            else:
                subcategory = "Election Results & Government Transitions"

        # Format dates
        parsed_date = pd.to_datetime(raw_date, errors="coerce")
        if pd.isna(parsed_date):
            continue
            
        event_date_str = parsed_date.strftime("%Y-%m-%d")
        
        # Sources
        s1_name = str(row.get("Source_1_Name", row.get("Primary_Source", "Official Gazette / Press")))
        s1_url = str(row.get("Source_1_URL", row.get("Source_URL", "https://www.documents.gov.lk/")))
        s2_name = str(row.get("Source_2_Name", ""))
        s2_url = str(row.get("Source_2_URL", ""))
        
        # Clean URLs
        if s1_url.lower() == "nan": s1_url = ""
        if s2_url.lower() == "nan": s2_url = ""
        
        records.append({
            "event_id": raw_id,
            "event_date": event_date_str,
            "announcement_timestamp": f"{event_date_str} 08:30:00",
            "event_category": category,
            "event_subcategory": subcategory,
            "event_title": str(row.get(title_col, "Untitled Political Event")),
            "event_description": str(row.get(desc_col, row.get("Policy_Summary", ""))),
            "involved_person_or_institution": str(row.get("Implementing_Authority", row.get("Involved_Entities", "Government of Sri Lanka"))),
            "affected_sector_if_known": str(row.get("Affected_Sectors", "All Market")),
            "source_name": s1_name,
            "source_url": s1_url,
            "secondary_source_name": s2_name,
            "secondary_source_url": s2_url,
            "verification_status": "Verified",
            "date_precision": "Day",
            "source_file": "Master_Events.csv",
            "source_row": idx + 2
        })
        
    df_events = pd.DataFrame(records)
    # Deduplicate by event_date, event_category, event_title
    before_dedup = len(df_events)
    df_events.drop_duplicates(subset=["event_date", "event_category", "event_title"], inplace=True)
    df_events.sort_values(by="event_date", inplace=True)
    df_events.reset_index(drop=True, inplace=True)
    
    print(f"Standardized {len(df_events)} events (removed {before_dedup - len(df_events)} duplicates).")
    cat_counts = df_events["event_category"].value_counts().to_dict()
    print("Event Category Breakdown:")
    for k, v in cat_counts.items():
        print(f"  {k}: {v}")
        
    # Save parquet
    parquet_path = PROCESSED_DIR / "cleaned_political_events.parquet"
    df_events.to_parquet(parquet_path, index=False)
    print(f"Saved {parquet_path}")
    
    # Save Excel exports
    xlsx_path = EXPORTS_DIR / "Combined_Political_Events.xlsx"
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        df_events.to_excel(writer, sheet_name="Combined_Events", index=False)
        for cat in ["GOVERNMENT_POLICY", "POLITICAL_ARREST", "ELECTION"]:
            df_sub = df_events[df_events["event_category"] == cat]
            df_sub.to_excel(writer, sheet_name=cat[:31], index=False)
    print(f"Saved {xlsx_path}")

    # Generate reports/event_data_quality.xlsx
    quality_records = []
    for col in df_events.columns:
        quality_records.append({
            "Column": col,
            "Total_Rows": len(df_events),
            "Non_Null": int(df_events[col].notnull().sum()),
            "Null_Count": int(df_events[col].isnull().sum()),
            "Missing_Rate_Pct": round(float(df_events[col].isnull().mean()) * 100, 2),
            "Unique_Values": int(df_events[col].nunique())
        })
    df_quality = pd.DataFrame(quality_records)
    with pd.ExcelWriter(REPORTS_DIR / "event_data_quality.xlsx", engine="openpyxl") as writer:
        df_quality.to_excel(writer, sheet_name="Quality_Report", index=False)
        pd.DataFrame(list(cat_counts.items()), columns=["Category", "Count"]).to_excel(writer, sheet_name="Category_Distribution", index=False)
    print("Saved reports/event_data_quality.xlsx")

    return df_events

if __name__ == "__main__":
    clean_events()
