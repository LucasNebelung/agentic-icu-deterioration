#!/usr/bin/env python
"""Give an Oracle-check set a practice patient, answered first and never scored.

    python oracle/bin/add_oracle_practice.py oracle/runs/oracle_validation_v2 \\
        --from oracle/runs/oracle_validation_v1/v06 --windows w01830,w02190 \\
        --views suggestion,evidence

Since 2026-11-08 the physician validation starts with a practice patient. The practice
patient comes from another set, so none of the scored patients is seen twice; its stay must
not be one of the set's. It is copied into the set as x01 with practice.json beside it. Under
--view crossover each practice half hour shows the view given here, so a physician has used both
screens - a suggestion, and the records alone - before block 1. Under raw, evidence or
suggestion it shows that view, like every other half hour. The answers carry practice: true
and the summary leaves them out.
"""
import argparse
import hashlib
import json
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("set", type=Path, help="the Oracle-check set (runs/<name>)")
parser.add_argument("--from", dest="source", type=Path, required=True,
                    help="a labelled patient folder of another set")
parser.add_argument("--windows", required=True, help="comma-separated window ids, in order")
parser.add_argument("--views", default=None,
                    help="per window, for --view crossover: suggestion or evidence (default: "
                         "the first a suggestion, the rest the records only)")
parser.add_argument("--alias", default="x01")
args = parser.parse_args()

target, source = args.set.resolve(), args.source.resolve()
windows = args.windows.split(",")
views = args.views.split(",") if args.views else ["suggestion"] + ["evidence"] * (len(windows) - 1)
if len(views) != len(windows) or set(views) - {"suggestion", "evidence"}:
    raise SystemExit("--views: one of suggestion/evidence per window")
if (target / "practice.json").exists() or (target / args.alias).exists():
    raise SystemExit(f"{target.name} already has a practice patient; remove practice.json and "
                     f"{args.alias}/ first")

entry = next(e for e in json.loads((source.parent / "manifest.json").read_text())["patients"]
             if e["alias"] == source.name)
taken = {e["icustay_id"] for e in json.loads((target / "manifest.json").read_text())["patients"]}
if entry["icustay_id"] in taken:
    raise SystemExit("that stay is one of the set's own patients: pick one from another set")
labels = json.loads((source / "annotation_resolved.json").read_text())
labelled = {w["window_id"] for w in labels["windows"]}
missing = [w for w in windows if w not in labelled]
if missing:
    raise SystemExit(f"no Oracle label for {', '.join(missing)} in {source}")

(target / args.alias).mkdir()
for name in ("payload.json", "annotation_resolved.json", "annotation_run.json"):
    if (source / name).exists():
        data = json.loads((source / name).read_text())
        if "patient_alias" in data:
            data["patient_alias"] = args.alias
        (target / args.alias / name).write_text(json.dumps(data))
practice = {
    "alias": args.alias,
    "source": f"{source.parent.name}/{source.name}",
    "source_payload_sha256": hashlib.sha256((source / "payload.json").read_bytes()).hexdigest(),
    "views": dict(zip(windows, views)),
    "entry": {**entry, "alias": args.alias, "role": "practice", "study_window_ids": windows},
    "note": "Practice patient: answered first, never scored (label_review_gui --oracle-validation).",
}
(target / "practice.json").write_text(json.dumps(practice, indent=1))
print(json.dumps({k: practice[k] for k in ("alias", "source", "views")}, indent=1))
