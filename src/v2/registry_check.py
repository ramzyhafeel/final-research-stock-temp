"""Phase 13: Single-Source-of-Truth Registry & Consistency Verification."""

from __future__ import annotations
import json
from pathlib import Path
from typing import Dict, List
import pandas as pd

from src.v2.config_loader import FIGURES_DIR, GATES_DIR, REPORTS_DIR, RESULTS_DIR


def verify_registry_and_charts() -> Dict[str, object]:
    reg_json_path = RESULTS_DIR / "registry.json"
    reg_pq_path = RESULTS_DIR / "registry.parquet"
    cat_path = FIGURES_DIR / "charts_catalog.json"

    assert reg_json_path.exists(), f"Missing {reg_json_path}"
    assert reg_pq_path.exists(), f"Missing {reg_pq_path}"
    assert cat_path.exists(), f"Missing {cat_path}"

    reg = json.loads(reg_json_path.read_text(encoding="utf-8"))
    df_pq = pd.read_parquet(reg_pq_path)
    cat = json.loads(cat_path.read_text(encoding="utf-8"))

    # 1. JSON vs Parquet scalar agreement
    pq_map = {}
    if {"key", "value"}.issubset(df_pq.columns):
        pq_map = dict(zip(df_pq["key"].astype(str), df_pq["value"].astype(str)))

    checks: List[str] = []
    # Check canonical values inside registry.json
    assert reg["data_and_events"]["master_events_count"] == 142
    assert reg["data_and_events"]["cleaned_stock_rows"] == 1234429
    assert reg["data_and_events"]["aspi_trading_days_2000_2025"] == 6198
    assert reg["test_evaluation"]["test_set_executed_once"] if "test_set_executed_once" in reg["test_evaluation"] else reg["run_metadata"]["test_set_executed_once"] is True

    champ_rows = [r for r in reg["test_evaluation"]["test_h5_leaderboard"] if r["model"] == "Ensemble_XGBoost_HistGB"]
    assert len(champ_rows) == 1
    champ = champ_rows[0]
    assert int(champ["n_test"]) == 9283
    assert abs(float(champ["oos_r2"]) - 0.03311) < 1e-4
    assert abs(float(champ["dir_acc_pct"]) - 53.72) < 0.05
    checks.append("registry_json_canonical_values_ok")

    # Leakage alarm guard across all Test h=5 Set C models
    for row in reg["test_evaluation"]["test_h5_leaderboard"]:
        if row["model"].startswith("Ablation_"):
            continue
        if row["oos_r2"] is not None and pd.notna(row["oos_r2"]):
            assert float(row["oos_r2"]) <= 0.15, f"LEAKAGE ALARM: {row['model']} OOS R2={row['oos_r2']}"
        if row["dir_acc_pct"] is not None and pd.notna(row["dir_acc_pct"]):
            assert float(row["dir_acc_pct"]) <= 65.0, f"LEAKAGE ALARM: {row['model']} DirAcc={row['dir_acc_pct']}"
    checks.append("leakage_alarm_guard_ok")

    # Parquet agreement on key metrics if present
    if pq_map:
        for k in ["data_and_events.master_events_count", "data_and_events.cleaned_stock_rows"]:
            if k in pq_map:
                part1, part2 = k.split(".", 1)
                assert str(reg[part1][part2]) == str(pq_map[k]), f"Mismatch {k}: {reg[part1][part2]} vs {pq_map[k]}"
        checks.append("registry_parquet_vs_json_ok")

    # 2. Charts catalog completeness (20 charts, each JSON+PNG+CSV present)
    assert len(cat) == 20, f"Expected 20 charts, got {len(cat)}"
    for item in cat:
        for fk in ["json_file", "png_file", "csv_file"]:
            fp = FIGURES_DIR / item[fk]
            assert fp.exists() and fp.stat().st_size > 100, f"Missing or empty chart file: {fp}"
    checks.append("all_20_charts_files_ok")

    # 3. Chart titles/takeaways cross-check against registry numbers
    by_id = {c["chart_id"]: c for c in cat}
    assert "n=9,283" in by_id["chart_12_leaderboard"]["title"]
    assert "53.72%" in by_id["chart_13_actual_vs_pred"]["title"] or "OOS R²=+0.0331" in by_id["chart_13_actual_vs_pred"]["title"]
    assert "41" in by_id["chart_01_aspi_events"]["title"]
    assert "142" in by_id["chart_02_aspi_volatility"]["title"]
    checks.append("chart_catalog_registry_alignment_ok")

    return {
        "status": "PASS",
        "checks": checks,
        "charts_count": len(cat),
        "parquet_rows": int(len(df_pq)),
        "git_commit": reg["run_metadata"]["git_commit"],
        "config_hash": reg["run_metadata"]["config_hash"],
    }


if __name__ == "__main__":
    res = verify_registry_and_charts()
    print(json.dumps(res, indent=2))
