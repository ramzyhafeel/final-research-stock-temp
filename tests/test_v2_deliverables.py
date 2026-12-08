"""Phase 17 Tests: Master Dataset Excel & Thesis/Guide/Viva/Presentation Single-Source-of-Truth Verification."""

import json
import docx
import pandas as pd
import pptx
from src.v2.config_loader import RESULTS_DIR, WORKSPACE_DIR


def test_deliverables_match_registry():
    reg = json.loads((RESULTS_DIR / "registry.json").read_text(encoding="utf-8"))
    champ = [r for r in reg["test_evaluation"]["test_h5_leaderboard"] if r["model"] == "Ensemble_XGBoost_HistGB"][0]

    # 1. Master Excel v2
    xl_p = WORKSPACE_DIR / "data" / "exports" / "CSE_Political_News_Master_Dataset_v2.xlsx"
    assert xl_p.exists()
    xl = pd.ExcelFile(xl_p, engine="openpyxl")
    assert len(xl.sheet_names) == 18
    df_ev = pd.read_excel(xl_p, sheet_name="Master_Events_142", engine="openpyxl")
    assert len(df_ev) == reg["data_and_events"]["master_events_count"] == 142
    df_lb = pd.read_excel(xl_p, sheet_name="Test_H5_Leaderboard", engine="openpyxl")
    row_c = df_lb[df_lb["model"] == "Ensemble_XGBoost_HistGB"].iloc[0]
    assert int(row_c["n_test"]) == int(champ["n_test"]) == 9283
    assert abs(float(row_c["oos_r2"]) - float(champ["oos_r2"])) < 1e-6

    # 2. Research Report DOCX, User Guide DOCX, Viva DOCX
    for fname, must_contain in [
        ("Final_Research_Report_v2.docx", [f"{champ['oos_r2']:+.5f}", "9,283", "142", "53.72%", "fd6b569a289b4944"]),
        ("User_Guide_v2.docx", ["8501", "results/registry.json", "2eec963"]),
        ("Viva_Questions_and_Answers_v2.docx", ["+0.03311", "53.72%", "50.44%", "0.532"]),
    ]:
        p = WORKSPACE_DIR / "docs" / fname
        assert p.exists() and p.stat().st_size > 10000
        d = docx.Document(p)
        txt = "\n".join([par.text for par in d.paragraphs] + [c.text for t in d.tables for r in t.rows for c in r.cells])
        for tok in must_contain:
            assert tok in txt, f"Token {tok} missing in {fname}"

    # 3. Presentation PPTX
    ppt_p = WORKSPACE_DIR / "docs" / "CSE_NewsPredict_Research_Presentation_v2.pptx"
    assert ppt_p.exists() and ppt_p.stat().st_size > 50000
    prs = pptx.Presentation(ppt_p)
    assert len(prs.slides) == 8
    ppt_txt = "\n".join(sh.text for sl in prs.slides for sh in sl.shapes if sh.has_text_frame)
    for tok in ["+0.03311", "53.72%", "142", "fd6b569a289b4944"]:
        assert tok in ppt_txt
