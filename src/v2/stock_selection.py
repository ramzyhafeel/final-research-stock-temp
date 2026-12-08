"""Phase 5: Training-Only Top-20 Sensitive Stock Selection with Liquidity Filters & Ranking Robustness."""

from __future__ import annotations
import json
from typing import Any, Dict, List
import numpy as np
import pandas as pd
from scipy import stats
import yaml

from src.v2.config_loader import CONFIG_DIR, DATA_V2_DIR, REPORTS_DIR, load_yaml


def _winsorized_abs_mean(arr: np.ndarray, upper_q: float = 0.95) -> float:
    x = np.abs(arr[np.isfinite(arr)])
    if len(x) == 0:
        return 0.0
    cap = np.quantile(x, upper_q)
    return float(np.mean(np.minimum(x, cap)))


def run_stock_selection_v2() -> Dict[str, Any]:
    splits = load_yaml(CONFIG_DIR / "splits.yaml")
    train_end = pd.Timestamp(splits["partitions"]["train"]["end_date"])

    df_cal = pd.read_parquet(DATA_V2_DIR / "trading_calendar.parquet").sort_values("session_idx_2000").reset_index(drop=True)
    df_stk = pd.read_parquet(DATA_V2_DIR / "cleaned_stock_data.parquet")
    df_imp = pd.read_parquet(DATA_V2_DIR / "event_study_stock_impacts.parquet")

    # Strictly filter to training period only (event t+21 <= train_end)
    cal_train = df_cal[df_cal["date"] <= train_end]
    max_train_t0_idx = int(cal_train["session_idx_2000"].max()) - 21

    imp_train = df_imp[df_imp["t0_session_idx"] <= max_train_t0_idx].copy()
    stk_train = df_stk[df_stk["date"] <= train_end].copy()
    stk_recent_train = stk_train[stk_train["date"] >= pd.Timestamp("2020-01-01")]

    # Compute training-period liquidity & active status per symbol
    liq_all = stk_train.groupby("stock_symbol").agg(
        train_days=("date", "count"),
        median_turnover_lkr=("turnover", "median"),
        median_volume=("trading_volume", "median"),
    )
    liq_recent = stk_recent_train.groupby("stock_symbol").agg(
        recent_2020_2021_days=("date", "count"),
        recent_median_turnover=("turnover", "median"),
    )
    liq = liq_all.join(liq_recent, how="left").fillna({"recent_2020_2021_days": 0, "recent_median_turnover": 0.0})

    rows: List[Dict[str, Any]] = []
    for sym, grp in imp_train.groupby("stock_symbol"):
        if sym not in liq.index:
            continue
        lrow = liq.loc[sym]

        pol = grp[grp["event_category"] == "GOVERNMENT_POLICY"]
        arr = grp[grp["event_category"] == "POLITICAL_ARREST"]
        ele = grp[grp["event_category"] == "ELECTION"]

        n_tot = len(grp)
        n_pol, n_arr, n_ele = len(pol), len(arr), len(ele)
        med_est_days = float(grp["est_traded_days"].median())
        med_to = float(lrow["median_turnover_lkr"]) if np.isfinite(lrow["median_turnover_lkr"]) else 0.0
        rec_days = int(lrow["recent_2020_2021_days"])

        # Objective coverage & liquidity qualification filters
        qualified = (
            n_tot >= 30
            and n_pol >= 5 and n_arr >= 5 and n_ele >= 5
            and med_est_days >= 70
            and med_to >= 500_000.0
            and rec_days >= 150
        )
        if not qualified:
            continue

        def cat_score(sub_df: pd.DataFrame) -> float:
            s1 = _winsorized_abs_mean(sub_df["scar_0_p1"].to_numpy(dtype=float))
            s5 = _winsorized_abs_mean(sub_df["scar_0_p5"].to_numpy(dtype=float))
            return 0.5 * s1 + 0.5 * s5

        def cat_median(sub_df: pd.DataFrame) -> float:
            x1 = np.abs(sub_df["scar_0_p1"].dropna().to_numpy(dtype=float))
            x5 = np.abs(sub_df["scar_0_p5"].dropna().to_numpy(dtype=float))
            m1 = float(np.median(x1)) if len(x1) else 0.0
            m5 = float(np.median(x5)) if len(x5) else 0.0
            return 0.5 * m1 + 0.5 * m5

        s_pol = cat_score(pol)
        s_arr = cat_score(arr)
        s_ele = cat_score(ele)

        m_pol = cat_median(pol)
        m_arr = cat_median(arr)
        m_ele = cat_median(ele)

        # Primary equal-weighted CSS
        css_equal = (s_pol + s_arr + s_ele) / 3.0
        # Alternative weightings for ranking robustness check
        css_count_wt = (n_pol * s_pol + n_arr * s_arr + n_ele * s_ele) / n_tot
        css_median = (m_pol + m_arr + m_ele) / 3.0
        css_policy_heavy = 0.50 * s_pol + 0.25 * s_arr + 0.25 * s_ele
        css_election_heavy = 0.25 * s_pol + 0.25 * s_arr + 0.50 * s_ele

        rows.append({
            "stock_symbol": sym,
            "company_code": grp["company_code"].iloc[0],
            "company_name": grp["company_name"].iloc[0],
            "sector": grp["sector"].iloc[0],
            "css_equal": round(css_equal, 4),
            "css_count_wt": round(css_count_wt, 4),
            "css_median": round(css_median, 4),
            "css_policy_heavy": round(css_policy_heavy, 4),
            "css_election_heavy": round(css_election_heavy, 4),
            "policy_sensitivity": round(s_pol, 4),
            "arrest_sensitivity": round(s_arr, 4),
            "election_sensitivity": round(s_ele, 4),
            "train_events_total": int(n_tot),
            "train_policy_events": int(n_pol),
            "train_arrest_events": int(n_arr),
            "train_election_events": int(n_ele),
            "train_trading_days": int(lrow["train_days"]),
            "recent_2020_2021_days": rec_days,
            "median_daily_turnover_lkr": round(med_to, 1),
            "median_est_traded_days": round(med_est_days, 1),
            "mean_abs_car_0_1_pct": round(float(grp["car_mm_0_p1"].abs().mean() * 100.0), 3),
            "mean_abs_car_0_5_pct": round(float(grp["car_mm_0_p5"].abs().mean() * 100.0), 3),
        })

    df_rank = pd.DataFrame(rows).sort_values("css_equal", ascending=False).reset_index(drop=True)
    df_rank["rank"] = np.arange(1, len(df_rank) + 1)

    # Ranking robustness checks across alternative weightings
    top20_base = set(df_rank.head(20)["stock_symbol"])
    robustness = {}
    for alt_col in ["css_count_wt", "css_median", "css_policy_heavy", "css_election_heavy"]:
        rho, pval = stats.spearmanr(df_rank["css_equal"], df_rank[alt_col])
        top20_alt = set(df_rank.sort_values(alt_col, ascending=False).head(20)["stock_symbol"])
        overlap = len(top20_base & top20_alt)
        jaccard = overlap / len(top20_base | top20_alt)
        robustness[alt_col] = {
            "spearman_rho": round(float(rho), 4),
            "p_value": round(float(pval), 6),
            "top20_overlap": int(overlap),
            "top20_jaccard": round(float(jaccard), 4),
        }

    df_top20 = df_rank.head(20).copy()

    # Save rankings & frozen Top 20
    with pd.ExcelWriter(REPORTS_DIR / "All_Stock_Rankings_v2.xlsx", engine="openpyxl") as writer:
        df_rank.to_excel(writer, sheet_name="All_Qualified_Rankings", index=False)
        df_top20.to_excel(writer, sheet_name="Frozen_Top_20", index=False)

    selected_records = df_top20.to_dict(orient="records")
    with open(DATA_V2_DIR / "selected_stocks.json", "w", encoding="utf-8") as f:
        json.dump(selected_records, f, indent=2)

    frozen_yaml = {
        "frozen_date": "2026-11-25",
        "selection_window": f"2000-01-03 to {train_end.strftime('%Y-%m-%d')} (training period only, max t0 idx={max_train_t0_idx})",
        "filters": {
            "min_total_train_events": 30,
            "min_events_per_category": 5,
            "min_median_est_traded_days": 70,
            "min_median_daily_turnover_lkr": 500000,
            "min_recent_2020_2021_days": 150,
        },
        "scoring_rule": "Equal category weights (1/3 each) over 0.5*winsorized_95(|SCAR[0,+1]|) + 0.5*winsorized_95(|SCAR[0,+5]|)",
        "qualified_universe_count": int(len(df_rank)),
        "ranking_robustness": robustness,
        "symbols": df_top20["stock_symbol"].tolist(),
    }
    with open(CONFIG_DIR / "frozen_top20_stocks.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(frozen_yaml, f, sort_keys=False)

    summary = {
        "phase": 5,
        "gate": "GATE_05_STOCK_SELECTION",
        "qualified_stocks_count": int(len(df_rank)),
        "top20_symbols": df_top20["stock_symbol"].tolist(),
        "top20_sectors": df_top20["sector"].value_counts().to_dict(),
        "ranking_robustness": robustness,
    }
    with open(REPORTS_DIR / "v2_phase5_stock_selection.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    res = run_stock_selection_v2()
    print(json.dumps(res, indent=2))
