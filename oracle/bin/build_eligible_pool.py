#!/usr/bin/env python
"""The patients the Oracle may label: clock screen passed and >= 5 monitored candidates.

    python oracle/bin/build_eligible_pool.py --screen runs/pool_clock_screen_v7.parquet \\
        --out runs/pool_eligible_v7.parquet --check-against runs/pool_eligible.parquet

A candidate is a RealICU window (30 min, starting on a 2-hour mark) with at least
MONITOR_MIN_MINUTES monitored minutes; a patient needs MIN_CANDIDATES of them to carry the
~10-window sample. "unverifiable" clock verdicts are excluded with the failures.

This is the rule runs/pool_eligible.parquet (2026-09-23, 3,419 patients) was made with;
--check-against re-derives that file's patients from the new screen and refuses to write
if any of them changed.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

GOLD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GOLD / "src"))
from icu_gold.extract import GOLD as SAMPLING, MONITOR_MIN_MINUTES, monitor_windows  # noqa: E402

MIN_CANDIDATES = 5
parser = argparse.ArgumentParser()
parser.add_argument("--screen", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--check-against", type=Path)
args = parser.parse_args()

stride = int(SAMPLING["candidate_stride_h"] * 60)
mw = monitor_windows(columns=["icustay_id", "end_min", "monitored_min"])
cand = mw[((mw.end_min - 30) % stride == 0) & (mw.monitored_min >= MONITOR_MIN_MINUTES)]
screen = pd.read_parquet(GOLD / args.screen if not args.screen.is_absolute() else args.screen)
screen["monitored_candidates"] = (screen.icustay_id.map(cand.groupby("icustay_id").size())
                                  .fillna(0).astype(int))

done = set()
for manifest in GOLD.glob("runs/*/manifest.json"):
    for p in json.loads(manifest.read_text()).get("patients", []):
        if (manifest.parent / p.get("alias", "") / "annotation_run.json").exists():
            done.add(p["subject_id"])
screen["already_labelled"] = screen.subject_id.isin(done)
screen["eligible"] = screen.verdict.eq("pass") & screen.monitored_candidates.ge(MIN_CANDIDATES)
pool = screen[screen.eligible].reset_index(drop=True)

if args.check_against:
    old = pd.read_parquet(GOLD / args.check_against)
    mine = pool.set_index("icustay_id").reindex(old.icustay_id)
    lost = int(mine.subject_id.isna().sum())
    moved = int((mine.split.values != old.split.values).sum())
    fewer = int((mine.monitored_candidates.values != old.monitored_candidates.values).sum())
    print(f"check against {args.check_against}: {len(old)} patients, {lost} no longer eligible, "
          f"{moved} changed split, {fewer} changed candidate count")
    if lost or moved or fewer:
        raise SystemExit("the rebuilt pool does not contain the old one unchanged - not writing")

pool.to_parquet(GOLD / args.out if not args.out.is_absolute() else args.out)
excluded = screen[~screen.eligible]
print(f"screened {len(screen)}: clock fail {int(excluded.verdict.eq('fail').sum())}, "
      f"unverifiable {int(excluded.verdict.eq('unverifiable').sum())}, "
      f"< {MIN_CANDIDATES} monitored candidates "
      f"{int((screen.verdict.eq('pass') & ~screen.eligible).sum())}")
print(f"eligible {len(pool)}: {pool.split.value_counts().to_dict()}")
print(pd.crosstab(pool.split, pool.cell, margins=True))
print("wrote", args.out)
