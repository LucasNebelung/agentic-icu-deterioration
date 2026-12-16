#!/usr/bin/env python
"""Draw the deliberately wrong suggestions for an Oracle check (2026-11-02).

    python oracle/bin/draw_controls.py oracle_validation_v1_gemini38flex \\
        --agree oracle_validation_v1,oracle_validation_v1_luna_rerun,oracle_validation_v1_sol61

Writes oracle/runs/<set>/controls.json: about --share of the set's half hours, only where
the set's Oracle and every --agree run give the same binary label, at most one per patient.
Refuses to overwrite. The console shows them with --view suggestion --controls.
"""
import argparse
import json
import sys
from pathlib import Path

GOLD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GOLD / "src"))
from icu_gold import study  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("set", help="Oracle-validation set under oracle/runs")
parser.add_argument("--agree", default="",
                    help="comma-separated runs over the same patients whose labels must agree")
parser.add_argument("--share", type=float, default=0.15)
parser.add_argument("--seed", type=int, default=20261102)
args = parser.parse_args()

info = study.draw_controls(GOLD / "runs" / args.set,
                           [GOLD / "runs" / r for r in args.agree.split(",") if r],
                           args.share, args.seed)
print(json.dumps({k: info[k] for k in ("set", "half_hours", "candidates", "controls")}, indent=1))
