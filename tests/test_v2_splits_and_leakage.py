"""Phase 16 Tests: Walk-Forward Purged Splits, Cluster Isolation & Automated Leakage Checks."""

import json
import pandas as pd
from src.v2.config_loader import DATA_V2_DIR, REPORTS_DIR
from src.v2.splits_and_leakage import get_final_train_test_indices, get_purged_walk_forward_folds


def test_walk_forward_purge_and_cluster_isolation():
    df = pd.read_parquet(
        DATA_V2_DIR / "ml_panel.parquet",
        columns=["origin_date", "session_idx_2000", "event_cluster_id", "active_event_id", "target_ret_5", "days_to_next_known_election"],
    )
    folds = get_purged_walk_forward_folds(df, horizon=5, purge_sessions=21)
    assert len(folds) == 5
    for f in folds:
        assert f["gap_sessions"] >= 21
        tr_clu = set(df.loc[f["train_idx"], "event_cluster_id"].unique()) - {"NONE"}
        va_clu = set(df.loc[f["val_idx"], "event_cluster_id"].unique()) - {"NONE"}
        assert tr_clu.isdisjoint(va_clu)

    tr_final, te_final = get_final_train_test_indices(df, horizon=5, purge_sessions=21)
    assert int(df.loc[te_final, "session_idx_2000"].min()) - int(df.loc[tr_final, "session_idx_2000"].max()) >= 22
    tr_f_clu = set(df.loc[tr_final, "event_cluster_id"].unique()) - {"NONE"}
    te_f_clu = set(df.loc[te_final, "event_cluster_id"].unique()) - {"NONE"}
    assert tr_f_clu.isdisjoint(te_f_clu)

    # Scheduled election lookahead must never be negative and no arrest lookahead feature may exist
    assert (df["days_to_next_known_election"].dropna() >= 0).all()
    assert not any("next_known_arrest" in c or "future_" in c for c in df.columns)


def test_leakage_audit_report_all_passed():
    rep = json.loads((REPORTS_DIR / "v2_phase6_leakage_audit.json").read_text(encoding="utf-8"))
    assert rep["check_a_corr_lt_0_25_passed"] is True
    assert rep["check_a_h1_shift1_collapse_passed"] is True
    assert rep["check_b_skill_at_chance_passed"] is True
    assert rep["check_c_purge_ge_21_passed"] is True
    assert rep["check_d_fold_isolation_passed"] is True
    assert rep["check_c_min_fold_purge_gap_sessions"] >= 21
