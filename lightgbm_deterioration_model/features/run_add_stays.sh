#!/usr/bin/env bash
# The 533 stays added when FIDDLE was dropped from the monitor cohort (2026-09-25),
# from downloaded numerics to the oracle addendum. work_full is never touched.
#
#   1. numerics:  scripts/fetch_panel_all.py --tag panel_mv   (run first; retried once here)
#   2. work_add:  cohort -> hourly grid -> raw minute matrix -> 30-min monitor coverage
#   3. oracle:  clock screen for the new patients only -> eligible pool v7 -> frozen addendum
#   4. Cohort_And_Split_Flow.drawio with the final numbers
#
# Usage: bash run_add_stays.sh   (from anywhere; logs to logs/run_add_stays.log)
set -euo pipefail
EWS="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$EWS/../.." && pwd)"
PY="$ROOT/agent/.venv-wfdb/bin/python"
cd "$EWS"
say() { echo "[$(date '+%F %T')] $*"; }

say "retry any failed downloads"
"$PY" scripts/fetch_panel_all.py --tag panel_mv | tail -3
if [ -s cohort/fetch_panel_mv_failed.txt ]; then
  say "still missing: $(wc -l < cohort/fetch_panel_mv_failed.txt) files - their stays build without them"
fi

export EWS_DIR="$EWS/work_add"
say "work_add cohort"
"$PY" scripts/make_full_cohort.py --records full_records_panel_mv.parquet --skip-built "$EWS/work_full"
say "grid";      "$PY" scripts/build_grid.py
say "raw";       "$PY" scripts/build_raw.py
say "coverage";  "$PY" scripts/build_monitor_coverage.py
unset EWS_DIR

cd "$ROOT/oracle"
say "clock screen (new patients only)"
python3 bin/clock_screen.py --previous runs/pool_clock_screen.parquet --out runs/pool_clock_screen_v7.parquet
say "eligible pool v7"
python3 bin/build_eligible_pool.py --screen runs/pool_clock_screen_v7.parquet \
  --out runs/pool_eligible_v7.parquet --check-against runs/pool_eligible.parquet
say "frozen addendum"
python3 bin/freeze_splits.py --seed 20260925 --pool runs/pool_eligible_v7.parquet \
  --exclude-frozen runs/splits_v6 --out runs/splits_v7_add
say "diagram"
python3 "$ROOT/agent/tools/draw_cohort_flow.py"
say "DONE"
