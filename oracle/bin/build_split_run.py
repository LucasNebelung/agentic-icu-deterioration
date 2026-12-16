#!/usr/bin/env python
"""Build the next wave of a frozen split into its own run directory. No model call.

    python oracle/bin/build_split_run.py --split test --n 12 --out oracle/runs/v6_test_w01

Takes the next --n patients of runs/splits_v6/<split>_order.csv that no earlier v6 run of
that split holds, and builds their payloads with RealICU's window selection (2-h candidates,
~10 per stay, 8 busy + 2 control) restricted to monitored windows. Prompt v6 (three answers)
and the lab-reported ranges come with the current contract and extract.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

GOLD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GOLD / "src"))
from icu_gold.extract import GOLD as SAMPLING, build, connect, stay_rows  # noqa: E402

CELLS = {"D_short": "died in the ICU, stay under 96 h", "D_long": "died in the ICU, stay 96 h or longer",
         "S_short": "survived the ICU, stay under 96 h", "S_long": "survived the ICU, stay 96 h or longer"}
parser = argparse.ArgumentParser()
parser.add_argument("--split", choices=("test", "val", "train"), required=True)
parser.add_argument("--n", type=int, required=True)
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--seed", type=int, default=20260923)
parser.add_argument("--frozen", type=Path, default=GOLD / "runs/splits_v6",
                    help="frozen order dir; runs/splits_v7_add holds the patients added when "
                         "FIDDLE was dropped (2026-09-25)")
args = parser.parse_args()

frozen = args.frozen
order = pd.read_csv(frozen / f"{args.split}_order.csv")
taken = set()
for manifest in GOLD.glob(f"runs/v*_{args.split}_w*/manifest.json"):
    taken |= {p["icustay_id"] for p in json.loads(manifest.read_text())["patients"]}
nxt = order[~order.icustay_id.isin(taken)].head(args.n)
if nxt.empty:
    raise SystemExit(f"no {args.split} patients left")
con = connect()
rows = stay_rows(con, nxt.icustay_id.tolist()).merge(nxt[["icustay_id", "cell", "position"]],
                                                     on="icustay_id")
rows = rows.sort_values("position")
rows["stratum"] = rows.cell
rows["stratum_description"] = rows.cell.map(CELLS)
selection = (f"Frozen {args.split} order ({frozen.relative_to(GOLD)}/{args.split}_order.csv, sha256 "
             f"{hashlib.sha256((frozen / f'{args.split}_order.csv').read_bytes()).hexdigest()[:16]}), "
             f"positions {int(nxt.position.min())}-{int(nxt.position.max())}; RealICU sampling "
             f"({SAMPLING['windows_per_stay']} windows, {SAMPLING['busy_rule']}), monitored windows only")
manifest = build(args.out, window_scheme="realicu_gold", annotate_windows="gold",
                 cohort=rows.to_dict("records"), selection=selection, selection_seed=args.seed,
                 skip_oversize=True, monitored_only=True)
built = manifest["patients"]
print(f"{len(built)} patients, {sum(len(p['window_ends_min']) for p in built)} windows, "
      f"{len(manifest.get('skipped_oversize', []))} oversize; cells "
      f"{pd.Series([p['stratum'] for p in built]).value_counts().to_dict()}")
