#!/usr/bin/env python
"""How many stays the Oracle may label, before and after the monitor-coverage rule.

Reads restricted data; writes nothing unless --out is given.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from icu_gold.extract import MONITOR_MIN_SPAN_H, STRATA, connect, eligible_pool  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--out", help="write the eligible stays (ids, span, stratum flags) to this parquet")
args = parser.parse_args()

con = connect()
before = eligible_pool(con, monitor_rule=False)
after = eligible_pool(con)


def count(frame):
    return f"{len(frame):4d} stays {frame.subject_id.nunique():4d} patients"


print(f"base filter, before the monitor rule      {count(before)}")
print(f"monitored span >= {MONITOR_MIN_SPAN_H} h (enforced)          {count(after)}")
for key in STRATA:
    print(f"   stratum {key:9s} {int(before[f'in_{key}'].sum()):4d} -> {int(after[f'in_{key}'].sum()):4d}")
onset = after[["vent_h", "vaso_h", "sepsis_h", "death_h"]].min(axis=1) * 60
has = onset.notna()
inside = has & (onset >= after.span_start_min) & (onset < after.span_end_min)
print(f"   documented panel onset: {int(has.sum())} stays, inside the labelled span: {int(inside.sum())}")
print(f"   labelled span: median {after.span_h.median():.1f} h, "
      f"{int(round(after.span_h.sum() * 2)):,} windows in total")
print("\nwith a different minimum span (same pool, same per-window rule):")
for hours in (8, 12, 16, 20, 24, 36):
    print(f"   >= {hours:2d} h  {count(before[before.span_h >= hours])}")
if args.out:
    after.to_parquet(args.out)
    print("wrote", args.out)
