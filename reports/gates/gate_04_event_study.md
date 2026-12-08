# Phase 4 Gate Report: Event Study (RQ1–RQ4)

**Status**: **PASSED**  
**Date**: 2026-11-25

## 1. What Was Done
- Implemented rigorous Market Model Event Study (`src/v2/event_study.py`) using split-adjusted daily log returns (`adj_close`) against ASPI log returns over estimation window `[-120, -21]` (minimum `40` clean observations, excluding non-consecutive jump artifacts).
- Evaluated windows `[-1,+1]`, `[0,+1]`, `[0,+5]`, `[0,+7]`, `[0,+21]`, and `[-5,+5]` across all political events, the 3 categories, the 4 election types (`Presidential`, `Parliamentary`, `Provincial`, `Local`), and election stages (`Polling_Result`, `Announcement_Dissolution`, `Crisis_Ruling`, `Postponement`).
- Computed parametric cross-sectional t-tests, **BMP standardized cross-sectional tests**, **Corrado non-parametric rank tests**, **Event-Cluster portfolio tests** (controlling for cross-sectional correlation on event days), **10,000-draw Placebo Permutation tests** against `3,710` non-event CSE trading dates, **Constant-Mean benchmark**, **Rule A (`t0 >= event_date`) sensitivity**, and **Benjamini–Hochberg FDR** correction.

## 2. Key Verified Findings (Honest Reporting)
- **Scale**: `22,261` usable stock-event observations across `138` events (`128` clusters) and `361` listed equities (first `4` events in Feb–Aug 2000 lie inside the initial `[-120,-21]` burn-in).
- **Short-Horizon Signed CAAR (`[0,+5]`)**:
  - All Political Events (`n_events=138, n_obs=20,785`): CAAR = `-0.25%` (`p_bmp_fdr=0.358`, `p_cluster_fdr=0.317`, `p_placebo_fdr=0.611`).
  - `GOVERNMENT_POLICY` (`n_events=63, n_obs=9,447`): CAAR = `-0.12%` (`p_bmp_fdr=0.383`, `p_cluster_fdr=0.671`, `p_placebo_fdr=0.810`).
  - `POLITICAL_ARREST` (`n_events=34, n_obs=5,671`): CAAR = `-0.35%` (`p_bmp_fdr=0.025`, `p_cluster_fdr=0.433`, `p_placebo_fdr=0.675`).
  - `ELECTION` (`n_events=41, n_obs=5,667`): CAAR = `-0.38%` (`p_bmp_fdr=0.383`, `p_cluster_fdr=0.435`, `p_placebo_fdr=0.580`).
  - By Election Type `[0,+5]`: Presidential `-0.70%` (`n_events=10`), Parliamentary `+0.73%` (`n_events=15`), Provincial `-1.14%` (`n_events=10`), Local `-0.59%` (`n_events=6`) — none survive cluster-level BH-FDR (`p_cluster_fdr >= 0.433`).
- **21-Session Horizon (`[0,+21]`)**:
  - `GOVERNMENT_POLICY` shows a cluster-significant negative drift: CAAR = `-2.03%` (`p_cluster_fdr=0.0178`, `p_corrado_fdr < 0.0001`), driving `All Political Events` `[0,+21]` CAAR = `-1.13%` (`p_cluster_fdr=0.0073`), though `p_placebo_fdr=0.374` indicates broad multi-week uncertainty.
- **Methodological Insight**: Naive stock-level tests (BMP, Corrado) appear significant at `[0,+1]` (`-0.23%`) and `[-1,+1]` (`-0.20%`) because stocks co-move on event days; once clustered by `event_cluster_id` or benchmarked against 10,000 non-event placebo draws, average signed short-term CAARs are indistinguishable from zero because positive and negative political shocks offset in sign.

## 3. Output Artifacts
- `data/v2/event_study_stock_impacts.parquet`
- `data/v2/event_study_summary_tests.parquet`
- `data/v2/event_study_caar_curves.parquet`
- `reports/Event_Study_Results_v2.xlsx`
- `reports/v2_phase4_event_study.json`

## 4. Gate 4 Checks
- [x] Market Model (`[-120, -21]`) log-return AR/CAR computed cleanly on split-adjusted prices.
- [x] BMP, Corrado rank, cluster-robust, 10,000-draw placebo, Constant-Mean, and Rule A sensitivity all computed.
- [x] BH-FDR multiple-testing correction applied across all slice × window hypotheses.

**Gate 4 Verdict**: **PASS** -> Proceed to Phase 5 (Training-Only Stock Selection & Freeze Top 20).
