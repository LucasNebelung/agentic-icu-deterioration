#!/usr/bin/env python3
"""The three checks of the reference labels in every measure (POST HOC, descriptive; thesis Appendix E, Table 22).

The Oracle's first labels of the agent test windows are the reference. Scored against them, with the metrics and the
patient bootstrap (2,000 resamples, seed 20261209) of the frozen results/official_analysis.py:

    rerun       the same Oracle model on the 60 windows of the 20 retest patients
    hydrogen    the second Oracle model, Gemini 4 Hydrogen, on all 897 agent test windows
    physician   the 30 half hours of the physician check, and apart the 20 with the Oracle's label shown and the 10
                with it withheld (the practice patient is left out)

No new label and no agent result is used. Only aggregates are written, no identifier and no record content.

    agent/.venv-wfdb/bin/python results/posthoc_label_checks.py     # -> results/output/posthoc_label_checks/result.json
"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "results"))
import official_analysis as oa  # noqa: E402

RUNS = REPO / "oracle/runs"
OUT = REPO / "results/output/posthoc_label_checks"
CLASSES, DET = oa.CLASSES, oa.DET


def physician_answers():
    """The last revision of the physician's answer per half hour: {(stay, window end): record}."""
    files = sorted((RUNS / "reviews").glob("*P01*v8_test10_random*.jsonl"))
    assert len(files) == 1, f"{len(files)} review files"
    last = {}
    for line in open(files[0]):
        r = json.loads(line)
        key = int(r["icustay_id"]), int(r["window"]["end_min"])
        if not r["practice"] and (key not in last or r["revision"] >= last[key]["revision"]):
            last[key] = r
    return last


def label(record):
    status = record["review"]["patient_status"]
    return status.get("label") if isinstance(status, dict) else status


def compare(reference, check, windows):
    """Every metric of the official analysis for one check, with its interval and the number of undefined resamples."""
    assert all(s["labels"].get(w) in CLASSES for s in (reference, check) for w in windows), "a window without a class"
    patient = np.array([check["subject"][stay] for stay, _ in windows])
    x, y = (oa.codes([s["labels"][w] for w in windows]) for s in (reference, check))
    scores = oa.score(oa.Bootstrap(patient), patient, x, {"check": y})["readers"]["check"]
    return {"windows": len(windows), "patients": len(set(patient)),
            "deteriorating_oracle": int((x == DET).sum()), "deteriorating_check": int((y == DET).sum()),
            "same_by_class": {c: [int(((x == i) & (y == i)).sum()), int((x == i).sum())] for i, c in enumerate(CLASSES)},
            "improving_against_stable": int(((x != y) & (x != DET) & (y != DET)).sum()),
            "metrics": {m: [scores[m][k] for k in ("value", "ci_low", "ci_high", "boot_undefined")] for m in oa.METRICS}}


def main():
    load = lambda folder, name: oa.load_oracle_set(RUNS / folder, True, name)
    first = load("official_v2_test_agent", "first labels")
    rerun = load("official_v2_test_agent_retest", "rerun")
    hydrogen = load("second_model_hydrogen_test_all299", "second Oracle model")
    answers = physician_answers()
    physician = {"labels": {k: label(r) for k, r in answers.items()},
                 "subject": {int(r["icustay_id"]): int(r["subject_id"]) for r in answers.values()}}
    result = {"rerun": compare(first, rerun, sorted(rerun["windows"])),
              "hydrogen": compare(first, hydrogen, sorted(hydrogen["windows"])),
              "physician": compare(first, physician, sorted(answers)),
              "physician, label shown": compare(first, physician, sorted(k for k, r in answers.items() if not r["blind"])),
              "physician, label withheld": compare(first, physician, sorted(k for k, r in answers.items() if r["blind"]))}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "result.json").write_text(json.dumps(result, indent=1) + "\n")
    for name, r in result.items():
        print(f"{name}: {r['windows']} windows of {r['patients']} patients, deteriorating {r['deteriorating_oracle']} (Oracle) "
              f"and {r['deteriorating_check']} (check), same label {r['same_by_class']}, "
              f"improving against stable {r['improving_against_stable']}")
        for m, (v, lo, hi, undefined) in r["metrics"].items():
            print(f"    {m:22s} " + ("not defined" if v is None else f"{v:.3f} [{lo:.3f}, {hi:.3f}]")
                  + (f", {undefined} resamples undefined" if undefined else ""))


if __name__ == "__main__":
    main()
