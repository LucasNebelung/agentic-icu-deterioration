#!/usr/bin/env python
"""Fix the half hours of an Oracle check that come without a suggestion (2026-12-14).

    python oracle/bin/draw_blind_windows.py oracle_validation_v6_test_retest \\
        --second second_model_hydrogen_test_retest --practice w00870

Writes oracle/runs/<set>/blind.json: every half hour where the set's Oracle and the second labeller
disagree on the binary label (deteriorating or not), plus --decoys half hours where they agree, drawn at
random. The console shows those with the records only (--view suggestion --blind), the rest with the
suggestion. Prints counts only, never a label. Refuses to overwrite.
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
parser.add_argument("--second", required=True, help="the second labeller's run of the set's source patients")
parser.add_argument("--decoys", type=int, default=0, help="agreed half hours also shown without a suggestion")
parser.add_argument("--seed", type=int, default=20261214)
parser.add_argument("--per-patient", type=int, default=0,
                    help="instead: this many half hours of every patient at random, whatever the labellers say")
parser.add_argument("--practice", default="", help="comma-separated half hours of the practice patient shown "
                                                    "without a suggestion (never scored)")
args = parser.parse_args()

info = study.draw_blind_windows(GOLD / "runs" / args.set, GOLD / "runs" / args.second, args.decoys, args.seed,
                                tuple(w for w in args.practice.split(",") if w), args.per_patient)
print(json.dumps({"set": info["set"], "half_hours": info["half_hours"], "disputed": info["disputed"],
                  "decoys": info["decoys"], "patients": len({w["alias"] for w in info["windows"]}),
                  "practice_windows": info["practice_windows"]}, indent=1))
