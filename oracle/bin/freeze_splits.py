#!/usr/bin/env python
"""Freeze the labelling order of every eligible patient, per split. No model call.

    python oracle/bin/freeze_splits.py --seed 20260923

Reads runs/pool_eligible.parquet (the clock screen plus the monitored-window rule) and
writes runs/splits_v6/{test,val,train}_order.csv: one row per patient, in the order they
will be labelled. Within a split each outcome x LOS cell is shuffled with the seed and the
cells are interleaved round robin, so a round stopped anywhere stays as balanced as the
pool allows. Patients already labelled in an earlier run (train only) are dropped.
Written once and never regenerated: the sha256 of each file goes into the manifest.

Addendum (2026-09-25): when FIDDLE was dropped from the cohort, 332 new patients joined the
pool. They are frozen as a separate addendum rather than by rewriting splits_v6:

    python oracle/bin/freeze_splits.py --seed 20260925 --pool runs/pool_eligible_v7.parquet \
        --exclude-frozen runs/splits_v6 --out runs/splits_v7_add
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

GOLD = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, required=True)
parser.add_argument("--out", type=Path, default=GOLD / "runs/splits_v6")
parser.add_argument("--pool", type=Path, default=GOLD / "runs/pool_eligible.parquet")
parser.add_argument("--exclude-frozen", type=Path, action="append", default=[],
                    help="frozen split dir whose patients are already ordered (repeatable)")
args = parser.parse_args()
# relative paths are read against oracle/, wherever the command is run from
args.out, args.pool = (p if p.is_absolute() else GOLD / p for p in (args.out, args.pool))
args.exclude_frozen = [p if p.is_absolute() else GOLD / p for p in args.exclude_frozen]
if args.out.exists():
    raise SystemExit(f"{args.out} exists - frozen manifests are never regenerated")

pool = pd.read_parquet(args.pool)
for frozen in args.exclude_frozen:
    for order in sorted(frozen.glob("*_order.csv")):
        pool = pool[~pool.subject_id.isin(pd.read_csv(order).subject_id)]
done = set()
for run in ("batch2_dense_v4", "batch3_sample8_v5", "gold_sample_v6"):
    manifest = json.loads((GOLD / "runs" / run / "manifest.json").read_text())
    for p in manifest["patients"]:
        if (GOLD / "runs" / run / p["alias"] / "annotation_run.json").exists():
            done.add(p["subject_id"])
args.out.mkdir(parents=True)
rng = np.random.default_rng(args.seed)
summary = {"seed": args.seed, "source": str(args.pool.relative_to(GOLD) if args.pool.is_relative_to(GOLD)
                                          else args.pool),
           "excluded_frozen": [str(f) for f in args.exclude_frozen], "files": {}}
for split in ("test", "val", "train"):
    frame = pool[(pool.split == split) & ~pool.subject_id.isin(done)]
    cells = {c: g.iloc[rng.permutation(len(g))] for c, g in frame.groupby("cell")}
    order, k = [], 0
    while any(k < len(g) for g in cells.values()):
        for c in sorted(cells):
            if k < len(cells[c]):
                order.append(cells[c].iloc[k])
        k += 1
    out = pd.DataFrame(order)[["subject_id", "icustay_id", "split", "cell", "los_h",
                               "first_careunit", "monitored_candidates"]]
    out.insert(0, "position", range(1, len(out) + 1))
    path = args.out / f"{split}_order.csv"
    out.to_csv(path, index=False)
    summary["files"][split] = {"patients": len(out), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                               "by_cell": out.cell.value_counts().to_dict(),
                               "dropped_already_labelled": int(pool[(pool.split == split)].subject_id.isin(done).sum())}
(args.out / "frozen.json").write_text(json.dumps(summary, indent=1) + "\n")
print(json.dumps(summary, indent=1))
