#!/usr/bin/env python3
"""Independent recount of the primary measure of the ablation of the model's reading (POST HOC, exploratory).

A second, short route to the numbers of results/posthoc_ablation.py, to catch a mistake in its plumbing. Nothing is
imported from results/official_analysis.py or from results/posthoc_ablation.py: own reading of the run records, own
exclusions, plain counting with pandas. Recounted: the analysis set (windows, patients), per arm the share of windows
in which the binary answer equals the model's call, and the five paired differences (point values, no intervals).
The result is compared with result.json of the main script; a difference above 1e-9 ends with exit code 1.

Where the records offer a second source, the recount takes it:
    the arm's answer     status.student.patient_status.label of its case file (the only source);
    the model's call     the reading logged in the official arm-B record of the window
                         (the main script takes the LightGBM table);
    the reference        only needed for the exclusion rule (one of the three classes): status.oracle of the official
                         arm-A record (the main script reads the Oracle set).
A window is analysed if it has such a reference label, a logged call, and in each of the four arms a run that is not
listed in failed_runs.json, has a case file, an answer of one of the three classes and no boundary violation.

BLIND RULE, as in the main script: a folder whose name contains "ablation" is opened only with --after-last-run.
Without it the recount works in stand-in mode (R = the official arm-B records, E = the official arm-A records) and
compares with the stand-in result. From the repository root:

    agent/.venv-wfdb/bin/python results/posthoc_ablation_recount.py --stand-in --llm qwen4
    agent/.venv-wfdb/bin/python results/posthoc_ablation_recount.py --after-last-run --llm qwen4     # after the real run
    (--first-patients 150 if the main script was run with it)
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "agent/src/raw/evaluable_outputs"
MANIFEST = REPO / "oracle/runs/official_v2_test_agent/manifest.json"          # patients in draw order, windows; no labels
FOLDERS = {"qwen4": ("official_v2_qwen4", "ablation_v1_qwen4"), "medgemma2": ("official_v2_medgemma2", "ablation_v1_medgemma2")}
RESULTS = {True: "results/output/posthoc_ablation_standin", False: "results/output/posthoc_ablation"}
CLASSES = ("improving", "stable", "deteriorating")
ARMS = ("A", "E", "R", "B")
DIFFERENCES = {"E - A": {"E": 1, "A": -1}, "B - R": {"B": 1, "R": -1}, "R - A": {"R": 1, "A": -1}, "B - E": {"B": 1, "E": -1},
               "(B - R) - (E - A)": {"B": 1, "R": -1, "E": -1, "A": 1}}
STAND_IN_NOTICE = "STAND-IN VALUES, NOT RESULTS: R = the official arm-B records, E = the official arm-A records."


def sealed(path):
    """True if the folder, as given or as resolved, lies in or is a folder whose name contains 'ablation'."""
    p = Path(path).resolve()
    parts = p.relative_to(REPO).parts if p.is_relative_to(REPO) else p.parts
    return any("ablation" in part.lower() for part in parts + (Path(path).name,))


def read_arm(folder, file_arm, windows):
    """One row per window for the runs of one arm in one folder: usable or not, and why not."""
    failed = set()
    if (folder / "failed_runs.json").exists():
        failed = {(int(e["icustay_id"]), int(e["cutoff"])) for e in json.loads((folder / "failed_runs.json").read_text())
                  if str(e["arm"]) == file_arm}
    rows = []
    for stay, end in windows:
        path = folder / f"case_{stay}_realistic_t{end}_status_none{'' if file_arm == 'A' else '_arm' + file_arm}.json"
        row = {"stay": stay, "end": end, "state": "ok", "det": None, "call": None, "reference": None, "patient": None}
        if (stay, end) in failed:
            row["state"] = "failed twice"
        elif not path.exists():
            row["state"] = "not run"
        else:
            d = json.loads(path.read_text())
            status, boundary = d.get("status") or {}, d.get("boundary") or {}
            label = ((status.get("student") or {}).get("patient_status") or {}).get("label")
            if boundary.get("violations") or boundary.get("late_entry_accesses"):
                row["state"] = "boundary violation"
            elif label not in CLASSES or not d["metadata"].get("answered", True):
                row["state"] = "not answered"
            row["det"] = label == "deteriorating"
            row["patient"] = d["metadata"].get("subject_id")
            row["reference"] = ((status.get("oracle") or {}).get("patient_status") or {}).get("label")
            row["call"] = next(((e.get("data") or {}).get("call") for e in d.get("tool_log") or []
                                if e.get("tool") == "DeteriorationModel"), None)
        rows.append(row)
    return pd.DataFrame(rows).set_index(["stay", "end"])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--llm", required=True, choices=sorted(FOLDERS))
    ap.add_argument("--stand-in", action="store_true")
    ap.add_argument("--after-last-run", action="store_true")
    ap.add_argument("--first-patients", type=int, default=None)
    ap.add_argument("--official-folder", default=None)
    ap.add_argument("--ablation-folder", default=None)
    ap.add_argument("--result", default=None, help="result.json of the main script (default: the folder of the mode)")
    args = ap.parse_args()
    if args.stand_in and args.after_last_run:
        ap.error("--stand-in and --after-last-run exclude each other")
    stand_in = not args.after_last_run
    official = Path(args.official_folder or RUNS / FOLDERS[args.llm][0])
    new = Path(args.ablation_folder or RUNS / FOLDERS[args.llm][1])
    # BLIND RULE: by the folder name, before any file is opened. In stand-in mode only the official folder is read,
    # and the folder of the new arms is not touched at all.
    if stand_in and sealed(official):
        raise SystemExit(f"REFUSED (blind rule): {official} holds ablation runs; it is opened only with --after-last-run.")

    patients = json.loads(MANIFEST.read_text())["patients"]
    patients = patients[:args.first_patients] if args.first_patients else patients
    windows = [(int(p["icustay_id"]), int(e)) for p in patients for e in p["window_ends_min"]]

    # where each arm is read from: (folder, the arm letter in the file names)
    source = {"A": (official, "A"), "B": (official, "B"),
              "R": (official, "B") if stand_in else (new, "R"), "E": (official, "A") if stand_in else (new, "E")}
    arm = {a: read_arm(folder, file_arm, windows) for a, (folder, file_arm) in source.items()}
    table = pd.DataFrame({"reference": arm["A"]["reference"], "call": arm["B"]["call"], "patient": arm["A"]["patient"]})
    for a in ARMS:
        table[f"state_{a}"], table[f"det_{a}"] = arm[a]["state"], arm[a]["det"]
    keep = table["reference"].isin(CLASSES) & table["call"].isin(CLASSES)
    for a in ARMS:
        keep &= table[f"state_{a}"] == "ok"
    kept = table[keep]
    call_det = kept["call"] == "deteriorating"
    same = {a: int((kept[f"det_{a}"].astype(bool) == call_det).sum()) for a in ARMS}
    share = {a: same[a] / len(kept) for a in ARMS}
    diff = {name: sum(w * share[a] for a, w in weights.items()) for name, weights in DIFFERENCES.items()}

    result_path = Path(args.result) if args.result else REPO / RESULTS[stand_in] / args.llm / "result.json"
    result = json.loads(result_path.read_text())
    if bool(result["stand_in"]) != stand_in:
        raise SystemExit(f"{result_path} is {'a stand-in' if result['stand_in'] else 'a real'} result; the recount is not.")
    theirs = result["primary"]
    worst = 0.0
    L = ([STAND_IN_NOTICE, ""] if stand_in else []) + [
        f"Independent recount of the primary measure (post hoc, exploratory), {args.llm}; compared with {str(result_path).replace(str(REPO) + '/', '')}",
        f"windows listed {len(windows)}; states by arm: " + "; ".join(f"{a} {dict(Counter(table[f'state_{a}']))}" for a in ARMS),
        f"windows without a 3-class reference label {int((~table['reference'].isin(CLASSES)).sum())}, without a logged "
        f"model call {int((~table['call'].isin(CLASSES)).sum())}",
        f"analysed: {len(kept)} windows, {kept['patient'].nunique()} patients   (main script: "
        f"{result['analysis_set']['windows']} windows, {result['analysis_set']['patients']} patients)", "",
        f"{'':20s}{'recount':>22s}{'main script':>22s}{'difference':>14s}"]
    ok = len(kept) == result["analysis_set"]["windows"] and kept["patient"].nunique() == result["analysis_set"]["patients"]
    for a in ARMS:
        d = share[a] - theirs["arms"][a]["value"]
        worst = max(worst, abs(d))
        ok &= same[a] == theirs["counts"][a]
        L.append(f"{'arm ' + a:20s}{f'{same[a]}/{len(kept)} = {100 * share[a]:.4f} %':>22s}"
                 f"{f'''{theirs['counts'][a]}/{theirs['windows']} = {100 * theirs['arms'][a]['value']:.4f} %''':>22s}{d:>14.1e}")
    for name in DIFFERENCES:
        d = diff[name] - theirs["differences"][name]["value"]
        worst = max(worst, abs(d))
        L.append(f"{name:20s}{f'{100 * diff[name]:+.4f} points':>22s}"
                 f"{f'''{100 * theirs['differences'][name]['value']:+.4f} points''':>22s}{d:>14.1e}")
    ok &= worst <= 1e-9
    L += ["", f"largest difference {worst:.1e}: " + ("THE RECOUNT AGREES with the main script (counts equal, values to 1e-9)."
                                                     if ok else "THE RECOUNT DIFFERS from the main script.")]
    text = "\n".join(L) + "\n"
    print(text, end="")
    (result_path.parent / "recount.txt").write_text(text, encoding="utf-8")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
