# Phase 3 Gate Report: Master Event Table & Trading Calendar Alignment

**Status**: **PASSED**  
**Date**: 2026-11-25

## 1. What Was Done
- Built the unified, deduplicated Master Event Table (`src/v2/event_alignment.py`) -> `data/v2/master_events.parquet`, `data/v2/aligned_events.parquet`, `reports/v2_master_events.csv`.
- Removed `7` exact duplicate real-world event records from `Master_Events.csv` (`149` -> `142` unique events across `141` unique event dates) and logged every dropped ID in `reports/v2_event_dedup_log.csv`.
- Fixed `Elections.csv` type mislabelings (where Presidential, Provincial, and Local elections had been tagged as `Parliamentary`) and standardized `election_type` and `event_stage` across all `142` events.
- Assigned stable `event_cluster_id` (`CLU-001`..`CLU-131`), grouping events within `<= 3` CSE trading sessions (`10` multi-event clusters, `131` independent clusters).
- Applied the documented **Conservative Alignment Rule (Rule B)** for date-only events (`t0` = first CSE trading session strictly after `event_date`, `t-1` = last trading session on or before `event_date`) to prevent intraday/overnight post-close leakage, while retaining **Rule A (`t0 >= event_date`)** as a sensitivity benchmark.

## 2. Key Verified Numbers
- **Master Event Count**: `142` verified events (`2000-02-14` to `2025-02-17`) across `131` clusters (`140` unique `t0` sessions).
- **Category Breakdown**:
  - `GOVERNMENT_POLICY`: `67`
  - `ELECTION`: `41` (`Parliamentary: 15`, `Provincial: 10`, `Presidential: 10`, `Local: 6`)
  - `POLITICAL_ARREST`: `34`
- **Election Stage Breakdown (`n = 41`)**:
  - `Polling_Result`: `27` (pre-scheduled polling/result dates)
  - `Announcement_Dissolution`: `10`
  - `Crisis_Ruling`: `2`
  - `Postponement`: `2`
- **Market Reaction Gap Distribution (calendar days from `event_date` to `t0`)**:
  - **Conservative Rule B (`t0 > event_date`, Primary)**: `1d: 80 (56.3%)`, `2d: 23 (16.2%)`, `3d: 27 (19.0%)`, `4d: 9 (6.3%)`, `13d: 1`, `25d: 1`, `51d: 1` (closures/holidays).
  - **Sensitivity Rule A (`t0 >= event_date`)**: `0d: 112 (78.9%)`, `1d: 6 (4.2%)`, `2d: 19 (13.4%)`, `3d: 2 (1.4%)`, `13d: 1`, `25d: 1`, `51d: 1`.

## 3. Output Artifacts
- `data/v2/master_events.parquet`
- `data/v2/aligned_events.parquet`
- `reports/v2_master_events.csv`
- `reports/v2_event_dedup_log.csv`
- `reports/v2_phase3_events.json`

## 4. Gate 3 Checks
- [x] `7` exact duplicate pairs removed and logged (`149 -> 142`).
- [x] Every election event has verified `election_type` (`0` "Other") and `event_stage`.
- [x] Every event has stable `event_id` and `event_cluster_id`.
- [x] Both conservative Rule B (`t0 > event_date`) and Rule A (`t0 >= event_date`) alignments stored with exact reaction-gap counts.

**Gate 3 Verdict**: **PASS** -> Proceed to Phase 4 (Event Study: RQ1–RQ4).
