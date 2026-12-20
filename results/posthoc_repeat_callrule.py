#!/usr/bin/env python3
"""The repeat (A'/B', 60 windows of the 20 retest patients) with the current Agent B (protocol row of 2026-12-19, "Agent B
of the repeat with the call-rule sentence").

    # check on stored data, before any record of the new runs is opened: the official repeat itself; the section it
    # computes must equal the one stored in results/output/official_analysis
    agent/.venv-wfdb/bin/python results/posthoc_repeat_callrule.py --stand-in

    # the real run, after the last planned run of both LLMs
    agent/.venv-wfdb/bin/python results/posthoc_repeat_callrule.py --after-last-run

First run: Agent A = the official arm A, Agent B = arm S of the call-rule rerun (merged_main of
results/posthoc_callrule_analysis.py). Second run: Agent A' = arm A of the official repeat (official_v2_<LLM>_repeat; the
code error did not touch it), Agent B' = arm S of callrule_v1_<LLM>_repeat, the same 60 windows. Loaders, window sets,
measures and patient bootstrap are those of the frozen results/official_analysis.py, imported and not edited.

Per LLM, balanced accuracy first, then recall (sensitivity), specificity and agreement with the reference:
  1. B' - A': the comparison of the two agents in the second run (windows valid in both arms of the second run);
  2. A' - A and B' - B, and the share of windows with the same binary answer (and the same of three classes) in both
     runs: the frozen script's own function `repeat`, as for the official 60-window repeat;
  3. B - A in the first run on the same windows, and (B' - A') - (B - A) on the windows valid in all four runs: how
     far the difference between the agents moved from one run to the next.
Every result is reported whichever way it comes out. Blind rule: the folders callrule_v1_*_repeat are opened only with
--after-last-run and only when both hold a record (case file or failure) of arm S for all 60 windows.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "results"))
import posthoc_callrule_analysis as PCA  # noqa: E402   checks the frozen script's sha256 on import
OA = PCA.OA

N_PATIENTS, N_WINDOWS = 20, 60
LLMS = {"qwen4": ("official_v2_qwen4_repeat", "callrule_v1_qwen4_repeat"),
        "medgemma2": ("official_v2_medgemma2_repeat", "callrule_v1_medgemma2_repeat")}
SHOWN = (("balanced_accuracy", "balanced accuracy"), ("sensitivity", "recall"), ("specificity", "specificity"),
         ("agreement_binary", "agreement, binary"), ("agreement_3class", "agreement, 3-class"))
A2, B2, APOS = "A'", "B'", "' - "
OUT = {False: "results/output/posthoc_repeat_callrule_standin", True: "results/output/posthoc_repeat_callrule"}


def fail(msg):
    raise SystemExit(f"CHECK FAILED: {msg}")


def planned_windows():
    """The 60 windows of the official repeat: the 20 retest patients of the test plan, all 3 agent windows."""
    plan = json.loads((OA.ORACLE_RUNS / "official_v1_test/official_plan.json").read_text())
    patients = json.loads((OA.ORACLE_RUNS / "official_v2_test_agent/manifest.json").read_text())["patients"]
    windows = {(int(p["icustay_id"]), int(e)) for p in patients if p["alias"] in plan["retest_aliases"]
               for e in p["window_ends_min"]}
    if len(windows) != N_WINDOWS or len({s for s, _ in windows}) != N_PATIENTS:
        fail(f"{len(windows)} planned windows, expected {N_WINDOWS} of {N_PATIENTS} patients")
    return windows


def missing_records(windows):
    """Records of arm S missing per folder: file names and the failure list only, no run record is opened."""
    gaps = {}
    for _, name in LLMS.values():
        folder = OA.OUTPUTS / name
        failures = folder / "failed_runs.json"
        failed = {(int(e["icustay_id"]), int(e["cutoff"]))
                  for e in (json.loads(failures.read_text()) if failures.exists() else []) if str(e["arm"]) == "S"}
        gaps[name] = sum(not (folder / PCA.case_name(s, t, "S")).exists() and (s, t) not in failed for s, t in windows)
    return gaps


def second_run(official_repeat, name, windows, first):
    """Arm A of the official repeat and arm S of the new folder (keyed as B), merged as the main analysis merges the
    first run (posthoc_callrule_analysis.merged)."""
    official = OA.load_agent_folder(OA.OUTPUTS / official_repeat, "repeat", True)
    folder = OA.load_agent_folder(OA.OUTPUTS / name, "repeat", True)
    arms = {k[2] for k in list(folder["runs"]) + list(folder["failed"])}
    if arms != {"S"}:
        fail(f"{name} holds arms {sorted(arms)}; expected arm S only")
    second = PCA.merged(official, folder, "S", f"{official['name']} (arm A) + {name} (arm S as B)")
    if (second["model"], second["prompt"], second["availability"]) != (first["model"], first["prompt"],
                                                                       first["availability"]):
        fail(f"{name}: model, prompt or availability rule differs from the first run")
    if any(OA.records(second, arm) != windows for arm in "AB"):
        fail(f"{second['name']}: its windows are not the planned {N_WINDOWS}")
    return second


def four_runs(first, second, oracle, lgbm, windows):
    """All four runs on the windows valid in each of them, one set of resamples: every difference, and the change of
    B - A from the first run to the second."""
    kept1, _ = OA.paired_set(windows, oracle, (first, "A"), (first, "B"), lgbm)
    kept2, _ = OA.paired_set(windows, oracle, (second, "A"), (second, "B"), lgbm)
    kept = sorted(set(kept1) & set(kept2))
    subj, ref, (a, b, a2, b2) = OA.window_arrays(kept, oracle, (first, "A"), (first, "B"), (second, "A"), (second, "B"))
    boot = OA.Bootstrap(subj)
    out = OA.score(boot, subj, ref, {"A": a, "B": b, "A'": a2, "B'": b2},
                   diffs=[("A", "B"), ("A'", "B'"), ("A", "A'"), ("B", "B'")])
    X = np.hstack([np.hstack([OA.bin_cols(ref, x), OA.tri_cols(ref, x)]) for x in (a, b, a2, b2)])
    point, bs = boot.sums(subj, X)
    change = lambda S, m: (OA.metric(S, 39, m) - OA.metric(S, 26, m)) - (OA.metric(S, 13, m) - OA.metric(S, 0, m))
    out["change_of_B_minus_A"] = {m: OA.est(change(point, m), change(bs, m)) for m in OA.METRICS}
    return out


def analyse(first, second, oracle, lgbm, windows):
    primary, _ = OA.paired_set(OA.records(first), oracle, (first, "A"), (first, "B"), lgbm)
    kept, excl = OA.paired_set(OA.records(second), oracle, (second, "A"), (second, "B"), lgbm)
    subj, ref, (a2, b2) = OA.window_arrays(kept, oracle, (second, "A"), (second, "B"))
    boot = OA.Bootstrap(subj)
    return {"second_run": {"exclusions": excl, "between_arms": OA.concordance(boot, subj, a2, b2),
                           "vs_reference": OA.score(boot, subj, ref, {"A'": a2, "B'": b2}, diffs=[("A'", "B'")])},
            "repeat": OA.repeat(first, second, oracle, primary),
            "four_runs": four_runs(first, second, oracle, lgbm, windows)}


def pct(e):
    return f"{100 * e['value']:.1f} [{100 * e['ci_low']:.1f}, {100 * e['ci_high']:.1f}]"


def pts(e):
    return f"{100 * e['value']:+.1f} [{100 * e['ci_low']:+.1f}, {100 * e['ci_high']:+.1f}]"


def summary(res):
    L = [res["notice"], ""]
    for llm, r in res["llms"].items():
        s, rep, four = r["second_run"], r["repeat"], r["four_runs"]
        v, w = s["vs_reference"], rep["B_vs_A_same_windows"]["vs_reference"]
        L += [f"{llm}: second run {v['n_windows']} windows of {v['n_patients']} patients ({v['n_deteriorating']} "
              f"deteriorating); excluded {s['exclusions']['excluded']} {s['exclusions']['excluded_by_first_reason']}"]
        for m, name in SHOWN:
            L.append(f"  {name}: A' {pct(v["readers"][A2][m])}, B' {pct(v["readers"][B2][m])}, "
                     f"B' - A' {pts(v['differences'][f'{B2} - {A2}'][m])}; first run, "
                     f"same windows ({w['n_windows']}), B - A {pts(w['differences']['B - A'][m])}; change "
                     f"({four['n_windows']}) {pts(four['change_of_B_minus_A'][m])}")
        for arm in "AB":
            c, x = rep[arm]["between_runs"], rep[arm]["vs_reference"]
            L.append(f"  {arm}' against {arm} ({c['n_windows']} windows): same binary answer {pct(c['agreement_binary'])} "
                     f"({c['binary_answers_differ']} differ), same of three classes {pct(c['agreement_3class'])} "
                     f"({c['3class_answers_differ']} differ), kappa binary {c['kappa_binary']['value']:.2f}; "
                     + ", ".join(f"{name} {pts(x['differences'][arm + APOS + arm][m])}" for m, name in SHOWN))
        L.append("")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--stand-in", action="store_true", help="the official arms and their 60-window repeat")
    mode.add_argument("--after-last-run", action="store_true", help="the second run (after its last run)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    real, windows = args.after_last_run, planned_windows()
    if real:                                              # both LLMs, before any record is opened
        gaps = missing_records(windows)
        if any(gaps.values()):
            fail(f"the second run is not complete (records missing: {gaps}); no answer is read before the last "
                 "planned run of both LLMs")
    oracle = OA.load_oracle_set(OA.resolve(OA.DEFAULT_ORACLE, OA.ORACLE_RUNS), True, "Oracle set")
    lgbm = OA.load_lgbm(OA.resolve(OA.DEFAULT_LGBM, REPO))
    res = {"notice": "POST HOC: the repeat on the 20 retest patients with the current Agent B" if real else
           "STAND-IN: the official arms and their 60-window repeat, no result",
           "frozen_sha256": PCA.FROZEN_SHA256, "llms": {}}
    for llm, (official_repeat, name) in LLMS.items():
        first = PCA.merged_main(llm, after_last_run=real)
        if real:
            second = second_run(official_repeat, name, windows, first)
        else:
            second = OA.load_agent_folder(OA.OUTPUTS / official_repeat, "repeat", True)
        r = analyse(first, second, oracle, lgbm, windows if real else OA.records(second))
        if not real:
            stored = json.loads((REPO / OA.DEFAULT_OUT / "analysis.json").read_text())["models"][llm]["repeat"]
            if json.loads(json.dumps(r["repeat"])) != stored:
                fail(f"{llm}: the repeat section differs from the stored official one")
            own = four_runs(first, first, oracle, lgbm, windows)      # a run against itself: nothing may move
            if any((e["value"], e["ci_low"], e["ci_high"]) != (0.0, 0.0, 0.0)
                   for e in own["change_of_B_minus_A"].values()):
                fail(f"{llm}: the first run against itself moves B - A")
            if own["n_patients"] != N_PATIENTS:
                fail(f"{llm}: {own['n_patients']} patients in the planned windows")
            e = own["differences"]["B - A"]["balanced_accuracy"]
            print(f"{llm}: repeat section equals the stored official one; a run against itself moves nothing; on the "
                  f"planned windows ({own['n_windows']} valid) the interval of B - A in balanced accuracy is "
                  f"{100 * (e['ci_high'] - e['ci_low']):.1f} points wide")
        res["llms"][llm] = {"first_run": first["name"], "second_run_folder": second["name"], **r}
    res["summary"] = summary(res)
    out = REPO / (args.out or OUT[real])
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(res, indent=1, default=str))
    (out / "summary.txt").write_text(res["summary"])
    if real:
        print(res["summary"])
    print(f"written to {out}")


if __name__ == "__main__":
    main()
