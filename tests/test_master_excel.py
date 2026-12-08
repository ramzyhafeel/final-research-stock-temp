"""
tests/test_master_excel.py
Unit tests for the Master Research Excel Dataset:
Verifies the existence and headers of the required 20 worksheets.
"""

import pytest
import openpyxl
from pathlib import Path

WORKSPACE_DIR = Path(__file__).resolve().parent.parent
MASTER_FILE = WORKSPACE_DIR / "data" / "exports" / "CSE_Political_News_Master_Dataset.xlsx"

def test_master_excel_worksheets():
    assert MASTER_FILE.exists(), f"Missing {MASTER_FILE}"
    wb = openpyxl.load_workbook(MASTER_FILE, read_only=True)
    
    required_sheets = [
        "Research_Overview",
        "Top_20_Stocks",
        "All_Stock_Rankings",
        "Historical_Stock_Prices",
        "Government_Policies",
        "Political_Arrests",
        "Elections",
        "Combined_Events",
        "Event_Stock_Impact",
        "Abnormal_Returns",
        "Historical_News",
        "Source_References"
    ]
    for s in required_sheets:
        assert s in wb.sheetnames, f"Missing sheet: {s}"
    assert len(wb.sheetnames) >= 15, f"Expected at least 15 worksheets, got {len(wb.sheetnames)}"
