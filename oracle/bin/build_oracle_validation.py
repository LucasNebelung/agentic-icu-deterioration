#!/usr/bin/env python
"""Draw a set for physicians to check the Oracle's labels (RealICU-Gold style).

    python oracle/bin/build_oracle_validation.py --name oracle_validation_v1 \\
        --readers P01,P02,P03,P04 --patients 8 --windows-per-patient 5

Writes oracle/runs/<name>/: Oracle-labelled test patients copied under neutral aliases
(v01 ...), balanced by outcome, none shared with any study or other set, and
oracle_validation.json. Refuses to overwrite. With --extend, the new set is a frozen set's
patients (and practice patient) unchanged plus new ones up to --patients:

    python oracle/bin/build_oracle_validation.py --name oracle_validation_v3 \\
        --extend oracle_validation_v2 --readers P01,P02,P03,P04 --patients 8

With --subset, the new set is a labelled set cut down to some of its patients (labels, key findings
and practice patient unchanged):

    python oracle/bin/build_oracle_validation.py --name oracle_validation_v4_gemini38flex \\
        --subset oracle_validation_v3_gemini38flex --keep v01,v03,v05,v06,v07,v08 --readers P01,P02,P03,P04

Each physician then labels every half hour:

    python oracle/tools/label_review_gui.py --oracle-validation oracle/runs/<name> --operator P01
"""
import argparse
import json
import sys
from pathlib import Path

GOLD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GOLD / "src"))
from icu_gold import study  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--name", required=True, help="set name under oracle/runs")
parser.add_argument("--runs", default="v6_test_w01,v6_test_w02,v6_test_w03",
                    help="labelled runs to draw from (default: the three v6 test waves)")
parser.add_argument("--readers", required=True, help="comma-separated physician ids")
parser.add_argument("--patients", type=int, default=8, help="patients in the set (even)")
parser.add_argument("--windows-per-patient", type=int, default=5,
                    help="half hours per patient, spread over its labelled windows")
parser.add_argument("--seed", type=int, default=20260924)
parser.add_argument("--extend", help="a set under oracle/runs to copy and add patients to "
                                     "(its half hours per patient are kept)")
parser.add_argument("--subset", help="a labelled set under oracle/runs to cut down to --keep")
parser.add_argument("--keep", help="with --subset: comma-separated aliases to keep")
parser.add_argument("--note", default="", help="with --subset or --from-run: why, written into the set")
parser.add_argument("--from-run", help="copy given patients of this labelled run (with --patients-of or --aliases), "
                                       "every labelled window; readers get fixed orders (P01 random, P02 reversed)")
parser.add_argument("--patients-of", help="with --from-run: take the patients of this run's manifest (by alias)")
parser.add_argument("--aliases", help="with --from-run: comma-separated aliases instead of --patients-of")
parser.add_argument("--sealed", default=None, help="with --from-run: the sealing rule, written into the set")
args = parser.parse_args()

if args.from_run:
    source = GOLD / "runs" / args.from_run
    if args.patients_of:
        aliases = [e["alias"] for e in json.loads((GOLD / "runs" / args.patients_of / "manifest.json")
                                                  .read_text())["patients"]]
    elif args.aliases:
        aliases = args.aliases.split(",")
    else:
        parser.error("--from-run needs --patients-of or --aliases")
    out = Path(args.name) if "/" in args.name else GOLD / "runs" / args.name
    info = study.build_oracle_validation_fixed(out.resolve(), source, aliases, args.readers.split(","),
                                               args.seed, args.note, args.sealed)
    # nothing about the labels or the outcome cells: only how many patients and windows, and the orders
    n_windows = sum(len(e["study_window_ids"]) for e in
                    json.loads((out / "manifest.json").read_text())["patients"])
    print(json.dumps({"name": info["name"], "from": args.from_run, "patients": len(info["patients"]),
                      "half_hours": n_windows, "readers": info["readers"], "orders": info["orders"]}, indent=1))
    raise SystemExit(0)

if args.subset:
    if not args.keep:
        parser.error("--subset needs --keep")
    info = study.subset_oracle_validation(GOLD / "runs" / args.name, GOLD / "runs" / args.subset,
                                          args.keep.split(","), args.note)
    info["readers"] = args.readers.split(",")
    (GOLD / "runs" / args.name / "oracle_validation.json").write_text(json.dumps(info, indent=1))
    print(json.dumps({k: info[k] for k in ("name", "subset_of", "dropped", "patients", "composition",
                                           "readers")}, indent=1))
    raise SystemExit(0)

if args.extend:
    info = study.extend_oracle_validation(GOLD / "runs" / args.name, GOLD / "runs" / args.extend,
                                          [GOLD / "runs" / r for r in args.runs.split(",")],
                                          args.readers.split(","), args.patients, args.seed)
    print(json.dumps({k: info[k] for k in ("name", "extends", "added", "patients", "composition",
                                           "oracle")}, indent=1))
    raise SystemExit(0)

info = study.build_oracle_validation(GOLD / "runs" / args.name,
                                     [GOLD / "runs" / r for r in args.runs.split(",")],
                                     args.readers.split(","), args.patients,
                                     args.windows_per_patient, args.seed)
print(json.dumps({k: info[k] for k in ("name", "patients", "composition", "oracle")}, indent=1))
print(f"\nper physician: {args.patients * args.windows_per_patient} half hours, labelled with "
      "the whole stay in view; no model runs needed")
