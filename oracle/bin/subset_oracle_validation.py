#!/usr/bin/env python
"""A smaller Oracle-check set cut from a larger one: the same patient folders, labels and practice patient. B.Sc.

    python oracle/bin/subset_oracle_validation.py oracle_validation_v6_test_retest oracle_validation_v7_test10 \\
        --second second_model_hydrogen_test_retest --n 10

Since 2026-12-15 a set of 10 patients (--n). Every patient with a half hour where the set's Oracle and the
second labeller disagree on the binary label is kept (those half hours are the point of the blind check), the rest
of the n are drawn at random from the other patients (--seed). Each reader keeps the order of the source set,
restricted to the kept patients, so P02 still reads in the exact reverse of P01. Prints counts only, never a label.
Refuses an existing target. Draw the blind half hours of the new set afterwards (bin/draw_blind_windows.py).
"""
import argparse
import json
import random
import shutil
import sys
from pathlib import Path

GOLD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GOLD / "src"))
from icu_gold import study  # noqa: E402

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("source")
p.add_argument("target")
p.add_argument("--second", required=True, help="the second labeller's run of the source patients")
p.add_argument("--n", type=int, default=10)
p.add_argument("--seed", type=int, default=20261215)
p.add_argument("--random", action="store_true",
               help="draw all n at random, whatever the labellers say (2026-12-15)")
a = p.parse_args()

src, dst = GOLD / "runs" / a.source, GOLD / "runs" / a.target
if dst.exists():
    raise SystemExit(f"{dst} exists")
manifest = json.loads((src / "manifest.json").read_text())
ov = json.loads((src / "oracle_validation.json").read_text())
own, theirs = study.window_labels(src), study.window_labels(GOLD / "runs" / a.second)
binary = lambda label: label == "deteriorating"
disputed = sorted({e["alias"] for e in manifest["patients"] for w in e["study_window_ids"]
                   if binary(own[(e["alias"], w)]) != binary(theirs[(e.get("source_alias") or e["alias"], w)])})
if a.random:
    disputed = []
if len(disputed) > a.n:
    raise SystemExit(f"{len(disputed)} patients carry a disputed half hour, more than --n {a.n}")
rest = sorted(e["alias"] for e in manifest["patients"] if e["alias"] not in disputed)
drawn = sorted(random.Random(a.seed).sample(rest, a.n - len(disputed)))
keep = set(disputed) | set(drawn)

dst.mkdir()
for alias in sorted(keep):
    shutil.copytree(src / alias, dst / alias)
for f in ("practice.json",):
    if (src / f).exists():
        shutil.copy2(src / f, dst / f)
practice = json.loads((src / "practice.json").read_text())["alias"] if (src / "practice.json").exists() else None
if practice and (src / practice).exists():
    shutil.copytree(src / practice, dst / practice)
(dst / "manifest.json").write_text(json.dumps(
    {**manifest, "patients": [e for e in manifest["patients"] if e["alias"] in keep]}, indent=1))
ov_new = {**ov, "name": dst.name, "patients": [x for x in ov["patients"] if x in keep],
          "orders": {r: [x for x in o if x in keep] for r, o in (ov.get("orders") or {}).items()},
          "subset_of": src.name, "subset_rule": (
              f"{len(drawn)} of the {len(rest)} patients drawn at random (seed {a.seed}); " if a.random else
              f"every patient with a half hour whose binary label the Oracle and {a.second} do not share "
              f"({len(disputed)}), plus {len(drawn)} drawn at random from the other {len(rest)} (seed {a.seed}); ") + (
              "reader orders = the source orders restricted to these patients"),
          "note": ov.get("note", "") + f" Cut to {a.n} patients on 2026-12-15"
                  + (", drawn at random." if a.random else ".")}
(dst / "oracle_validation.json").write_text(json.dumps(ov_new, indent=1))
orders = ov_new["orders"]
print(json.dumps({"target": dst.name, "patients": len(keep), "with_disputed": len(disputed), "drawn": len(drawn),
                  "half_hours": sum(len(e["study_window_ids"]) for e in manifest["patients"] if e["alias"] in keep),
                  "P02_reverse_of_P01": orders.get("P02") == list(reversed(orders.get("P01", [])))}, indent=1))
