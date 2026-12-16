#!/usr/bin/env python3
"""POST HOC, EXPLORATORY: the ablation of the model's reading (Agent R and Agent E beside the official Agent A and B).

Fixed before the runs in oracle/protocol/bsc_freeze_2026-12-08.md, row of 2026-12-14 "POST HOC, written before the
runs: ablation of the model's reading", and in the planning note PLAN_ABLATION.md (sections 2, 4, 10). Where the two differ the
protocol row holds. Nothing here changes the official analysis: results/official_analysis.py is imported (loaders,
exclusion rules, patient bootstrap, metric functions) and never edited, and the official folders are only read.

QUESTION. The official comparison shows that the deterioration model's reading moves the agent's answers towards the
model's call. Which part of the reading does that: the reading proper (probabilities, call, earlier calls, with the
line on how far to trust it) or the explanation (the four strongest signals)?

DESIGN, per agent LLM (each LLM is analysed on its own), a 2 x 2 of reading and explanation:

                              without the explanation            with the explanation
    without the reading       A  no model (official)             E  explanation only (new)
    with the reading          R  reading, no explanation (new)   B  the full reading (official)

    A and B are the official runs and were not rerun. R and E ran later on the same 897 test windows, one run each.

MEASURES (plan section 4). "[plan]" marks what the plan lists and the shorter protocol row does not name.
    Primary     Share of windows in which the arm's binary answer (deteriorating or not) equals the model's call.
                It needs no reference label. Per arm, and five paired comparisons on the same windows:
                    E - A                the explanation alone, without a verdict
                    B - R                the explanation on top of the reading
                    R - A                the reading alone
                    B - E                the reading on top of the explanation
                    (B - R) - (E - A)    whether the explanation matters more or less once a verdict is there
                B - A, the official comparison of the whole reading, stands beside them on the same windows for
                reference; it is not a sixth comparison of the ablation.
    Secondary, descriptive
        S1  the primary measure split by the model's call (deteriorating, not deteriorating) and [plan] by the four
            cells of the model's confusion matrix against the reference (right calls of not deteriorating and of
            deteriorating, missed deteriorations, false alarms);
        S2  agreement with the reference where the model's call was right and where it was wrong, and [plan] the gross
            changes against Agent A per cell (how many windows changed in each direction; counts);
        S3  share of windows called deteriorating, balanced accuracy, recall, specificity, [plan] precision and binary
            agreement (the rows of the thesis figure);
        S4  among the windows where the official Agent A differed from the model's call: the share in which E, R and
            B give the model's answer (switch percentage), [plan] split by whether the model was right. A defines
            these windows, so its own level (0 by construction) is not shown and nothing is compared with it; the
            three arms are compared with each other (B - R, B - E, R - E);
        S5  tool use per run: calls of the reading tools, planning calls, all own tool calls.
    Run health of the new arms (failed twice, forced closes, second attempts) is counted from the same records. The
    clock audit and the leakage audit are separate scripts (agent/checks, agent/tools) and are not repeated here.

RULES (all from the plan and the protocol row)
    Analysis set   The exclusion rules of the official analysis (its paired_set), applied to four arms: a window
                   stays if it has a reference label of one of the three classes, a model reading, and in EVERY arm a
                   run that answered, did not fail twice and broke no boundary. All four arms are scored on the same
                   windows; the excluded ones are counted by arm and by reason. If an LLM completed only stage 1, the
                   set is the first 150 patients in draw order (--first-patients 150); that choice never follows a
                   result.
    Intervals      Patient bootstrap of the official analysis: 2,000 resamples, seed 20261209, percentile intervals.
                   ONE set of resamples per LLM, shared by every estimate and every difference of that LLM.
    No tests       No significance test and no correction for the five comparisons. Estimates with intervals,
                   labelled post hoc and exploratory. "Equals" in the plan's table of outcomes means that the interval
                   of a paired difference includes zero; the thesis then states the bound, not "no effect".
    Small strata   The official rule (MIN_STRATUM_WINDOWS = 10): a share whose stratum holds fewer than 10 windows is
                   given as counts only, without percentage or interval. For strata inside the reference's
                   deteriorating windows this is the rule as the plan words it ("fewer than 10 deteriorating windows").
    Model's call   From the LightGBM table of the official analysis (deteriorating against the other two classes);
                   the call logged in each run record of B, R and E must equal it.

BLIND RULE. No answer of arm R or E is read, scored or plotted before the last planned run has finished. The script
therefore opens a folder whose name contains "ablation" only with --after-last-run. Without that flag it runs in
stand-in mode and says so. The flag is the caller's statement that the last planned run has finished, of BOTH LLMs
(run-health row of 2026-12-14: Qwen4's answers stay unscored until MedGemma 2's last planned run has finished). The
script itself can only see whether an LLM it is asked for is complete: it stops if a window of the analysed stage
has no record yet. --first-patients holds for every LLM of the call; run the LLMs apart if their stages differ.

STAND-IN MODE (--stand-in, also the default without --after-last-run). For testing the plumbing on official records
only: R is read from the official arm-B records and E from the official arm-A records. Output goes to
results/output/posthoc_ablation_standin/<llm>/ and every file says at its top that the values are stand-ins and not
results. The identities that must then hold are asserted: B - R = 0 and E - A = 0 with intervals [0, 0] in every
measure, R - A and B - E equal to the official B - A, and B - A in the primary measure equal to the plan's planning
value (Appendix A: +12.1 [+9.6, +14.6] on Qwen4, +11.7 [+8.8, +14.8] on MedGemma 2).

CHECKS, in this order; each must hold or the script stops. No run record of an ablation folder is opened before 1 to 3
have passed (a real run first looks only at the folder's file names and failed_runs.json, to see that it is complete):
    1  results/official_analysis.py is the file whose checksum the official analysis recorded;
    2  A, B and the model's call on all official windows reproduce results/output/official_analysis/analysis.json
       (every metric with its interval, B - A, the analysis set and the exclusions) to 1e-9, with the frozen functions;
    3  this script's own measure code, run with the stand-ins on the official windows, gives the identities above and
       the official numbers (also the official deference shares, the tool calls per run and every number of
       results/output/posthoc_by_call/by_call_numbers.json, gross changes included). It runs before every real run;
    4  the run records of all four arms agree in model, prompt version, seed, step and tool-call limits, availability
       rule and tools offered (plan section 7); R and E were shown the blocks their arm stands for; every run of B, R
       and E carries the model's reading in its log, equal to the LightGBM table, and no run of A does;
    5  layout of the new folder (below): any difference stops the script with a message, nothing is skipped silently.

WHAT THE REAL RUN READS. Arms A and B: agent/src/raw/evaluable_outputs/official_v2_<llm>/. Arms R and E:
    agent/src/raw/evaluable_outputs/ablation_v1_<llm>/case_<icustay_id>_realistic_t<window end, min>_status_none_arm<R|E>.json
    agent/src/raw/evaluable_outputs/ablation_v1_<llm>/failed_runs.json      (only if a run failed twice)
as tools/run_official_agents.py --arms RE writes them. Nothing else of that folder is opened (no log, no trace, not
the first attempts under failed/).

OUTPUTS, aggregates only (no stay or patient id), in results/output/posthoc_ablation/<llm>/:
    summary.txt           the text printed to the screen: checks, analysis set, every measure with its interval
    result.json           everything, for the thesis text and the Appendix E table
    figure_numbers.json   what the thesis figure needs, so that no figure script touches a run record:
        n_windows, n_patients, n_deteriorating, n_not_deteriorating     the common analysis set
        arms                  ["A", "E", "R", "B"]
        readers[arm][key]     an estimate {value, ci_low, ci_high} as a share (0 to 1), the layout of analysis.json;
                              key: balanced_accuracy, sensitivity, specificity, precision, called_deteriorating,
                              agreement_binary and gave_model_answer (the six rows of fig_ablation_sketch + agreement)
        differences[key][c]   the same keys; c one of the five comparisons or "B - A" (the official comparison,
                              for reference); an estimate in share units
        by_call[cell]         the layout of by_call_numbers.json with four arms; cell: all, right, right_not,
                              right_det, wrong, wrong_missed, wrong_false, call_not, call_det. Per cell: n; per arm X:
                              X (agreement with the reference as a share), X_right, X_same (gave the model's answer)
                              and X_det (called deteriorating) as counts; d[c] and d_same[c]: the comparisons (as
                              above) of the agreement and of the share that gave the model's answer; estimated
                              (false: counts only, the shares and comparisons are null)

USAGE, from the repository root (agent/.venv-wfdb/bin/python has numpy and pandas; the system python3 has not):
    agent/.venv-wfdb/bin/python results/posthoc_ablation.py --stand-in --llm qwen4          # test, official records only
    agent/.venv-wfdb/bin/python results/posthoc_ablation.py --after-last-run --llm qwen4    # THE real run
    agent/.venv-wfdb/bin/python results/posthoc_ablation.py --after-last-run --llm medgemma2 [--first-patients 150]
Independent recount of the primary measure: results/posthoc_ablation_recount.py.
"""
import argparse
import hashlib
import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "results"))
import official_analysis as OA  # noqa: E402   the frozen script: imported, never edited

LLMS = {"qwen4": ("Qwen4", "official_v2_qwen4", "ablation_v1_qwen4"),
        "medgemma2": ("MedGemma 2", "official_v2_medgemma2", "ablation_v1_medgemma2")}
ARMS = ("A", "E", "R", "B")                       # the order of the thesis's sentences
ARM_TEXT = {"A": "no model (official run)", "E": "explanation only (new)",
            "R": "reading without the explanation (new)", "B": "the full reading (official run)"}
OFFICIAL_ARMS, NEW_ARMS = ("A", "B"), ("R", "E")
STAND_IN_FOR = {"R": "B", "E": "A"}               # stand-in mode: which official arm's records stand in for a new arm
READING_PARTS = {"R": ("reading", "trust"), "E": ("explanation",)}      # run_mimic.READING_PARTS of the new arms
INTERACTION = "(B - R) - (E - A)"
FIVE = ("E - A", "B - R", "R - A", "B - E", INTERACTION)                 # plan 2.2, protocol row
WHOLE = "B - A"                                   # the official comparison, on the common windows: for reference only
ISOLATES = {"E - A": "the explanation alone, without a verdict", "B - R": "the explanation on top of the reading",
            "R - A": "the reading alone", "B - E": "the reading on top of the explanation",
            INTERACTION: "whether the explanation matters more or less once a verdict is there",
            WHOLE: "for reference, not one of the five: the whole reading (the official comparison) on these windows"}
AMONG_NEW = ("B - R", "B - E", "R - E")           # S4: the three arms that can switch, compared with each other
REFERENCE_METRICS = {"called_deteriorating": "share called deteriorating", "balanced_accuracy": "balanced accuracy",
                     "sensitivity": "recall", "specificity": "specificity", "precision": "precision [plan]",
                     "agreement_binary": "binary agreement [plan]"}
CELLS = {"all": "all windows", "call_not": "model called not deteriorating", "call_det": "model called deteriorating",
         "right": "model's call right", "right_not": "  right, called not deteriorating [plan]",
         "right_det": "  right, called deteriorating [plan]", "wrong": "model's call wrong",
         "wrong_missed": "  wrong: a deterioration it missed [plan]", "wrong_false": "  wrong: a false alarm [plan]"}
PLANNING = {"qwen4": ("+12.1", "+9.6", "+14.6"), "medgemma2": ("+11.7", "+8.8", "+14.8")}    # plan, Appendix A
SETTINGS = ("model", "prompt version", "seed", "max_steps", "max_tool_calls", "availability rule", "tools offered")
TOL = 1e-9
REAL_OUT, STANDIN_OUT = "results/output/posthoc_ablation", "results/output/posthoc_ablation_standin"
BY_CALL = REPO / "results/output/posthoc_by_call/by_call_numbers.json"
CASE_NAME = re.compile(r"case_(\d+)_realistic_t(\d+)_status_none(?:_arm([A-Z]))?\.json")     # run_mimic's naming
STAND_IN_NOTICE = ("STAND-IN VALUES, NOT RESULTS. Arm R is read from the official arm-B records and arm E from the "
                   "official arm-A records, to test the script. No record of the ablation runs was opened. "
                   "Nothing in this file says anything about Agent R or Agent E.")
REAL_NOTICE = ("POST HOC, EXPLORATORY (protocol row of 2026-12-14, fixed before the runs). Estimates with patient-"
               "bootstrap intervals; no significance test, no correction for the five comparisons.")


def fail(message):
    raise SystemExit("CHECK FAILED: " + message)


# ---- the blind rule ---------------------------------------------------------------------------------------------
def sealed_name(path):
    """True if a part of the path below the repository, as given or as resolved, contains 'ablation'."""
    for p in (Path(path), Path(path).resolve()):
        try:
            parts = p.relative_to(REPO).parts
        except ValueError:
            parts = p.parts
        if any("ablation" in part.lower() for part in parts):
            return True
    return False


def blind_guard(path, after_last_run):
    """BLIND RULE: called before a folder of run records is listed or opened. By the name, so nothing is read first."""
    if sealed_name(path) and not after_last_run:
        raise SystemExit(f"REFUSED (blind rule): {path} holds ablation runs. No answer of arm R or E is read before the "
                         "last planned run has finished. --after-last-run is for the real run after that; without it "
                         "the script works in stand-in mode on the official folders only.")


# ---- loading ----------------------------------------------------------------------------------------------------
def check_layout(path, arms):
    """File NAMES only, before any file of the folder is opened: the folder must exist and hold run records named as
    run_mimic names them, of exactly the arms expected. Any difference stops the script."""
    want = " and ".join(arms)
    if not path.is_dir():
        fail(f"LAYOUT: the folder {path} does not exist (run records of arms {want} expected there).")
    names = sorted(p.name for p in path.glob("case_*.json"))
    odd = [n for n in names if not CASE_NAME.fullmatch(n)]
    found = Counter(CASE_NAME.fullmatch(n).group(3) or "A" for n in names if CASE_NAME.fullmatch(n))
    if not names or odd or set(found) != set(arms):
        fail(f"LAYOUT: {path} does not look as expected. Expected run records "
             f"case_<stay>_realistic_t<end>_status_none[_arm<X>].json of arms {want} and of no other arm (arm A has "
             f"no suffix). Found {len(names)} case files, by arm in the name: {dict(sorted(found.items()))}; "
             f"{len(odd)} names that do not fit{': ' + ', '.join(odd[:5]) if odd else ''}. Nothing was read.")
    return dict(sorted(found.items()))


def run_details(path):
    """Second pass over the same case files, for what the frozen loader does not keep: the settings the plan wants
    compared across the four arms, the blocks of the reading the arm was shown, the attempt, and the planning calls."""
    out = {}
    for f in sorted(path.glob("case_*.json")):
        data = json.loads(f.read_text())
        meta = data.get("metadata") or {}
        # the agent's own calls: everything in the tool log except the reading shown with the handover
        own = [e.get("tool") for e in data.get("tool_log") or [] if (e.get("data") or {}).get("shown") != OA.HANDOFF]
        parts = meta.get("reading_parts")
        out[(int(meta["icustay_id"]), int(meta["prediction_time_minutes"]), str(meta["arm"]))] = {
            "seed": meta.get("seed"), "max_steps": meta.get("max_steps"), "max_tool_calls": meta.get("max_tool_calls"),
            "tools_offered": tuple(meta.get("tools_offered") or ()),
            "reading_parts": tuple(parts) if parts is not None else None,
            "attempt": meta.get("attempt"), "planning_calls": own.count("Plan")}
    return out


def read_run_folder(path, arms, after_last_run):
    """The one place where a folder of run records is opened: blind rule, layout by names, then the frozen loader
    (answers, boundary audit, tool log, failed_runs.json) and the second pass."""
    blind_guard(path, after_last_run)
    by_name = check_layout(path, arms)
    folder = OA.load_agent_folder(path, "main", True)
    in_records = {a for _, _, a in list(folder["runs"]) + list(folder["failed"])}
    if in_records - set(arms):
        fail(f"LAYOUT: {path.name} holds records of arm(s) {sorted(in_records - set(arms))}; expected only {arms}.")
    note = "case files whose name differs from their metadata"
    if folder["notes"].get(note):
        fail(f"LAYOUT: {path.name}: {folder['notes'][note]} {note}.")
    details = run_details(path)
    if set(details) != set(folder["runs"]):
        fail(f"{path.name}: the two passes over the case files do not see the same runs.")
    return folder, details, by_name


def stand_in(folder, details):
    """Stand-in for the ablation folder: arm R := the official arm-B records, arm E := the official arm-A records."""
    new = {old: arm for arm, old in STAND_IN_FOR.items()}                       # B -> R, A -> E
    return ({**folder, "name": folder["name"] + " (stand-in)",
             "runs": {(s, t, new[a]): r for (s, t, a), r in folder["runs"].items()},
             "failed": {(s, t, new[a]): r for (s, t, a), r in folder["failed"].items()}},
            {(s, t, new[a]): d for (s, t, a), d in details.items()})


def stage_windows(oracle_path, oracle, first):
    """Plan section 3: the analysis set of an LLM is the largest stage it completed in full. Stage 1 = the first 150
    patients in draw order, and the manifest lists the patients in draw order (as run_official_agents.py --first)."""
    patients = json.loads((oracle_path / "manifest.json").read_text())["patients"]
    if first is not None and not 0 < first <= len(patients):
        raise SystemExit(f"--first-patients {first}: the set has {len(patients)} patients")
    stays = {int(p["icustay_id"]) for p in (patients[:first] if first else patients)}
    return {w for w in oracle["windows"] if w[0] in stays}, len(stays), len(patients)


def preflight(path, universe):
    """Real run only, before anything is computed: by file NAMES and failed_runs.json, every window of the analysed
    stage must have a record of arm R and of arm E. Otherwise the last planned run has not finished."""
    check_layout(path, NEW_ARMS)
    failed = set()
    if (path / "failed_runs.json").exists():
        failed = {(int(e["icustay_id"]), int(e["cutoff"]), str(e["arm"]))
                  for e in json.loads((path / "failed_runs.json").read_text())}
    missing = {arm: sum(not (path / f"case_{s}_realistic_t{t}_status_none_arm{arm}.json").exists()
                        and (s, t, arm) not in failed for s, t in universe) for arm in NEW_ARMS}
    if any(missing.values()):
        raise SystemExit(f"REFUSED: {path.name} is not complete for the analysed stage ({len(universe)} windows): "
                         f"windows without a run record or a failure entry: {missing}. No answer is analysed before "
                         "the last planned run. If the LLM completed stage 1 only (the first 150 patients in draw "
                         "order), the protocol's stage rule applies: --first-patients 150.")


# ---- statistics: the frozen bootstrap, with the five comparisons on the same resamples -------------------------
def differences(values, which=FIVE + (WHOLE,)):
    """values[arm] = (point value, its 2,000 resampled values). Each paired difference is taken resample by resample,
    so every difference of one LLM rests on the same resamples; the interval is the frozen percentile interval."""
    def minus(x, y):
        return values[x][0] - values[y][0], values[x][1] - values[y][1]
    out = {}
    for name in which:
        if name == INTERACTION:
            (p1, b1), (p2, b2) = minus("B", "R"), minus("E", "A")
            out[name] = OA.est(p1 - p2, b1 - b2)
        else:
            out[name] = OA.est(*minus(*name.split(" - ")))
    return out


def measures(boot, subj, ref, call, ans, runs, plans):
    """Every measure of plan section 4 on one analysis set. ref, call, ans[arm]: class codes per window (reference,
    model's call, the arm's answer); runs[arm]: the run records; plans[arm]: planning calls per run."""
    det_ref, det_call = ref == OA.DET, call == OA.DET
    det = {arm: ans[arm] == OA.DET for arm in ARMS}                 # the arm's binary answer
    same = {arm: det[arm] == det_call for arm in ARMS}              # ... equals the model's call (primary measure)
    agree = {arm: det[arm] == det_ref for arm in ARMS}              # ... equals the reference
    right = det_call == det_ref                                     # the model's call was right
    every = np.ones(len(ref), dtype=bool)

    def ratio(num, den):
        """sum(num) / sum(den) over the windows, and in each resample of the patients."""
        point, bs = boot.sums(subj, np.column_stack([num, den]))
        with np.errstate(divide="ignore", invalid="ignore"):
            return (point[0] / point[1] if point[1] else math.nan), bs[:, 0] / bs[:, 1]

    def share(hit, stratum, arms=ARMS, which=FIVE + (WHOLE,)):
        """Share of the windows of `stratum` in which hit[arm] holds. SMALL-STRATA RULE: fewer than 10 windows in the
        stratum -> counts only."""
        n = int(stratum.sum())
        out = {"windows": n, "patients": int(len(set(subj[stratum]))), "estimated": n >= OA.MIN_STRATUM_WINDOWS,
               "counts": {arm: int((hit[arm] & stratum).sum()) for arm in arms}}
        if out["estimated"]:
            v = {arm: ratio(hit[arm] & stratum, stratum) for arm in arms}
            out["arms"] = {arm: OA.est(*v[arm]) for arm in arms}
            out["differences"] = differences(v, which)
        return out

    def against_reference(name):
        """A metric of the frozen script (bin_metric) per arm, with the five comparisons."""
        cols = {arm: OA.bin_cols(ref, ans[arm]) for arm in ARMS}                   # tp fp fn tn per window
        n_det = int(det_ref.sum())
        out = {"estimated": min(n_det, len(ref) - n_det) >= OA.MIN_STRATUM_WINDOWS,
               "counts": {arm: dict(zip(("tp", "fp", "fn", "tn"), (int(x) for x in cols[arm].sum(0)))) for arm in ARMS}}
        if out["estimated"]:
            v = {}
            for arm in ARMS:
                point, bs = boot.sums(subj, cols[arm])
                v[arm] = (float(OA.bin_metric(point, name)), OA.bin_metric(bs, name))
            out["arms"] = {arm: OA.est(*v[arm]) for arm in ARMS}
            out["differences"] = differences(v)
        return out

    def per_run(x):
        """Mean per run of a count x[arm], with the five comparisons; the median beside it."""
        v = {arm: ratio(x[arm], every) for arm in ARMS}
        return {"arms": {arm: OA.est(*v[arm]) for arm in ARMS}, "differences": differences(v),
                "median": {arm: float(np.median(x[arm])) for arm in ARMS}}

    def changes(m, arm):
        """Gross changes of an arm against Agent A in the windows m (counts; the net difference hides them)."""
        a, x = det["A"] & m, det[arm] & m
        return {"A_det_arm_not": int((a & ~det[arm]).sum()), "A_not_arm_det": int((x & ~det["A"]).sum()),
                "both_det": int((a & x).sum()), "both_not": int((m & ~det["A"] & ~det[arm]).sum()),
                "only_A_right": int((m & agree["A"] & ~agree[arm]).sum()),
                "only_arm_right": int((m & agree[arm] & ~agree["A"]).sum()),
                "towards_model_call": int((m & ~same["A"] & same[arm]).sum()),
                "away_from_model_call": int((m & same["A"] & ~same[arm]).sum())}

    out = {}
    # PRIMARY: the binary answer equals the model's call, all windows
    out["primary"] = share(same, every)
    # the same numbers by the frozen proportion functions (two routes to one value; skipped in a set below 10 windows)
    for arm in ARMS if out["primary"]["estimated"] else ():
        e = OA.proportion(boot, subj, same[arm], every)
        if any(abs(e[q] - out["primary"]["arms"][arm][q]) > 1e-12 for q in ("value", "ci_low", "ci_high")):
            fail(f"primary measure, arm {arm}: this script and the frozen proportion() disagree")
    for name in FIVE[:4] if out["primary"]["estimated"] else ():
        x, y = name.split(" - ")
        e = OA.proportion_diff(boot, subj, same[y], every, same[x], every)
        if any(abs(e[q] - out["primary"]["differences"][name][q]) > 1e-12 for q in ("value", "ci_low", "ci_high")):
            fail(f"primary measure, {name}: this script and the frozen proportion_diff() disagree")

    # S1 + S2: by the model's call and by the cells of its confusion matrix against the reference
    masks = {"all": every, "call_not": ~det_call, "call_det": det_call,
             "right": right, "right_not": right & ~det_call, "right_det": right & det_call,
             "wrong": ~right, "wrong_missed": ~right & ~det_call, "wrong_false": ~right & det_call}
    out["by_model_call"] = {
        key: {"label": CELLS[key].replace(" [plan]", "").strip(), "windows": int(m.sum()),
              "deteriorating": int((m & det_ref).sum()),
              "gave_model_answer": share(same, m),                          # S1
              "agreement_with_reference": share(agree, m),                  # S2
              "called_deteriorating": {arm: int((det[arm] & m).sum()) for arm in ARMS},
              "changes_against_A": {arm: changes(m, arm) for arm in ("E", "R", "B")}}
        for key, m in masks.items()}

    # S3: against the reference, all windows (the frozen metric functions)
    out["against_reference"] = {name: against_reference(name) for name in REFERENCE_METRICS}

    # S4: switch percentage. The windows are defined by the official Agent A; E, R and B are compared with each other.
    differs = ~same["A"]
    stay_right = {arm: ~same[arm] for arm in ARMS}
    out["switch"] = {
        "windows_where_A_differs_from_the_model": int(differs.sum()),
        "all": share(same, differs, ("E", "R", "B"), AMONG_NEW),
        "model_right": share(same, differs & right, ("E", "R", "B"), AMONG_NEW),        # A wrong, advice right (RAIR)
        "model_wrong": share(same, differs & ~right, ("E", "R", "B"), AMONG_NEW),       # A right, advice wrong
        "model_wrong_stays_right": share(stay_right, differs & ~right, ("E", "R", "B"), AMONG_NEW)}      # (RSR)

    # S5: tool use per run (the agent's own calls; the reading shown with the handover is not a call)
    reading = {arm: np.array([len(r["reading_calls"]) for r in runs[arm]], float) for arm in ARMS}
    distinct = {arm: np.array([len(set(r["reading_calls"])) for r in runs[arm]], float) for arm in ARMS}
    calls = {arm: np.array([r["tool_calls"] for r in runs[arm]], float) for arm in ARMS}
    out["tool_use"] = {"reading_tool_calls_per_run": per_run(reading), "distinct_reading_tools_per_run": per_run(distinct),
                       "planning_calls_per_run": per_run(plans), "tool_calls_per_run": per_run(calls),
                       "runs_with_a_planning_call": share({arm: plans[arm] > 0 for arm in ARMS}, every)}
    return out


# ---- the analysis set and the analysis --------------------------------------------------------------------------
def four_arm_set(universe, oracle, lgbm, src):
    """ANALYSIS SET (plan section 4): the frozen paired_set decides, once for the official pair and once for the new
    pair; a window stays if it stays in both. The excluded windows are counted here by their first reason over all
    four arms (the frozen order) and by arm, and the count must agree with the frozen function's."""
    kept_ab, ex_ab = OA.paired_set(universe, oracle, (src["A"], "A"), (src["B"], "B"), lgbm)
    kept_re, ex_re = OA.paired_set(universe, oracle, (src["R"], "R"), (src["E"], "E"), lgbm)
    kept = sorted(set(kept_ab) & set(kept_re))
    first, states = Counter(), {arm: Counter() for arm in ARMS}
    for w in sorted(universe):
        label = oracle["labels"].get(w)
        reasons = ["no_reference_label"] if label not in OA.CLASSES + (OA.INSUFFICIENT,) else \
            ["insufficient_data"] if label == OA.INSUFFICIENT else []
        if w not in lgbm["p"]:
            reasons.append("no_model_reading")
        state = {arm: OA.run_state(src[arm], *w, arm) for arm in ARMS}
        for arm in ARMS:
            states[arm][state[arm]] += 1
        reasons += [r for r in OA.RUN_REASONS if r in state.values()]
        if reasons:
            first[reasons[0]] += 1
    frozen = {"A": ex_ab["run_states"]["first"], "B": ex_ab["run_states"]["second"],
              "R": ex_re["run_states"]["first"], "E": ex_re["run_states"]["second"]}
    if sum(first.values()) != len(universe) - len(kept) or any(dict(sorted(states[a].items())) != frozen[a] for a in ARMS):
        fail("the exclusion count over four arms does not agree with the frozen paired_set")
    return kept, {"windows_in_the_stage": len(universe),
                  "excluded_by_first_reason": {r: first[r] for r in OA.EXCLUSION_ORDER},
                  "excluded": sum(first.values()), "analysed": len(kept),
                  "run_states_by_arm": {arm: dict(sorted(states[arm].items())) for arm in ARMS},
                  "analysed_for_A_and_B_alone": len(kept_ab),
                  "windows_lost_through_the_new_arms": len(set(kept_ab) - set(kept))}


def analyse(universe, oracle, lgbm, src, det):
    """src[arm]: the folder (frozen loader) that holds the arm; det[arm]: its second-pass details."""
    kept, excl = four_arm_set(universe, oracle, lgbm, src)
    if not kept:
        fail("no window left to analyse")
    subj, ref, answers = OA.window_arrays(kept, oracle, *[(src[arm], arm) for arm in ARMS])
    call = OA.codes([lgbm["call"][w] for w in kept])
    boot = OA.Bootstrap(subj)                 # ONE set of resamples for every estimate and difference of this LLM
    runs = {arm: [src[arm]["runs"][(s, t, arm)] for s, t in kept] for arm in ARMS}
    plans = {arm: np.array([det[arm][(s, t, arm)]["planning_calls"] for s, t in kept], float) for arm in ARMS}
    det_ref, det_call = ref == OA.DET, call == OA.DET
    return {"exclusions": excl,
            "analysis_set": {"windows": len(kept), "patients": int(len(set(subj))), "deteriorating": int(det_ref.sum()),
                             "model_calls_deteriorating": int(det_call.sum()),
                             "true_negatives": int((~det_call & ~det_ref).sum()), "true_positives": int((det_call & det_ref).sum()),
                             "false_negatives": int((~det_call & det_ref).sum()), "false_positives": int((det_call & ~det_ref).sum())},
            **measures(boot, subj, ref, call, dict(zip(ARMS, answers)), runs, plans)}


# ---- checks -----------------------------------------------------------------------------------------------------
def close(mine, theirs, what):
    if (mine is None) != (theirs is None) or (mine is not None and abs(mine - theirs) > TOL):
        fail(f"{what}: {mine} here, {theirs} in the stored official numbers")
    return 1


def same_estimate(mine, theirs, what):
    return sum(close(mine[q], theirs[q], f"{what} ({q})") for q in ("value", "ci_low", "ci_high"))


def check_official(llm, main, oracle, lgbm, off):
    """CHECK 2: A, B and the model's call on ALL official windows, computed with the frozen functions exactly as
    analyse_model does, must reproduce the stored official analysis to 1e-9. Before anything new is computed."""
    kept, excl = OA.paired_set(OA.records(main), oracle, (main, "A"), (main, "B"), lgbm)
    subj, ref, (a, b) = OA.window_arrays(kept, oracle, (main, "A"), (main, "B"))
    call = OA.codes([lgbm["call"][w] for w in kept])
    arms = OA.score(OA.Bootstrap(subj), subj, ref, {"A": a, "B": b, "LightGBM": call}, diffs=[("A", "B")])
    mine = {"windows": len(kept), "patients": int(len(set(subj))), "deteriorating": int((ref == OA.DET).sum())}
    if mine != {k: off["analysis_set"][k] for k in mine}:
        fail(f"{llm}: analysis set {mine}, official {off['analysis_set']}")
    if excl["excluded_by_first_reason"] != off["exclusions"]["excluded_by_first_reason"]:
        fail(f"{llm}: exclusions {excl['excluded_by_first_reason']}, official {off['exclusions']['excluded_by_first_reason']}")
    n = 0
    for reader in ("A", "B", "LightGBM"):
        for m in OA.METRICS:
            n += same_estimate(arms["readers"][reader][m], off["arms"]["readers"][reader][m], f"{llm} {reader} {m}")
    for m in OA.METRICS:
        n += same_estimate(arms["differences"]["B - A"][m], off["arms"]["differences"]["B - A"][m], f"{llm} B - A {m}")
    return (f"passed: {n} values (estimate, lower and upper limit; A, B, the model's call and B - A in "
            f"{len(OA.METRICS)} metrics) reproduce the official analysis to 1e-9; analysis set "
            f"{mine['windows']} windows, {mine['patients']} patients, {mine['deteriorating']} deteriorating; exclusions equal")


def blocks(d, path=()):
    """Every block of the result that carries paired differences."""
    if isinstance(d, dict):
        if "differences" in d:
            yield "/".join(path), d
        for k, v in d.items():
            if k != "differences":
                yield from blocks(v, path + (str(k),))


def check_plumbing(llm, s, off, by_call):
    """CHECK 3: s = this script's analysis of the official windows with the stand-ins (R := official B, E := official
    A). The identities and the official numbers must come out, or the measure code is wrong."""
    n_zero = n_off = n_call = 0
    for path, blk in blocks(s):
        d, arms = blk["differences"], blk.get("arms", {})
        for name in ("B - R", "E - A", INTERACTION):                 # R - B = 0 and E - A = 0, intervals [0, 0]
            if name in d:
                if (d[name]["value"], d[name]["ci_low"], d[name]["ci_high"]) != (0.0, 0.0, 0.0):
                    fail(f"{llm}, stand-in, {path}: {name} is {d[name]}, not 0 [0, 0]")
                n_zero += 1
        if WHOLE in d:                                               # R - A and B - E are both B - A
            same_estimate(d["R - A"], d[WHOLE], f"{llm}, stand-in, {path}: R - A against B - A")
            same_estimate(d["B - E"], d[WHOLE], f"{llm}, stand-in, {path}: B - E against B - A")
        if "R" in arms and (arms["R"] != arms["B"] or ("A" in arms and arms["E"] != arms["A"])):
            fail(f"{llm}, stand-in, {path}: the stand-in arms do not equal their sources")
    for k in ("windows", "patients", "deteriorating"):
        if s["analysis_set"][k] != off["analysis_set"][k]:
            fail(f"{llm}, stand-in: analysis set {k} {s['analysis_set'][k]}, official {off['analysis_set'][k]}")
    for m in REFERENCE_METRICS:                                      # the levels of A and B and B - A, official
        blk = s["against_reference"][m]
        for arm in OFFICIAL_ARMS:
            n_off += same_estimate(blk["arms"][arm], off["arms"]["readers"][arm][m], f"{llm} {arm} {m}")
        n_off += same_estimate(blk["differences"][WHOLE], off["arms"]["differences"]["B - A"][m], f"{llm} B - A {m}")
    dfr = off["rq3"]["deference"]["binary"]                          # S4 against the official deference shares
    if s["switch"]["windows_where_A_differs_from_the_model"] != dfr["model_differs_from_A"]:
        fail(f"{llm}: windows where A differs from the model's call")
    for mine, theirs in (("all", "all"), ("model_right", "model_right"), ("model_wrong", "model_wrong")):
        n_off += same_estimate(s["switch"][mine]["arms"]["B"], dfr[f"B_gives_model_answer_{theirs}"], f"{llm} switch {mine}")
    for what in ("tool_calls_per_run", "reading_tool_calls_per_run"):         # S5 against the official review
        mine, theirs = s["tool_use"][what], off["rq3"]["review"][what]
        for arm in OFFICIAL_ARMS:
            n_off += same_estimate(mine["arms"][arm], theirs[arm], f"{llm} {what} {arm}")
            n_off += close(mine["median"][arm], theirs[f"median_{arm}"], f"{llm} {what} median {arm}")
        n_off += same_estimate(mine["differences"][WHOLE], theirs["B - A"], f"{llm} {what} B - A")
    if by_call is not None:                                          # S1 + S2 against posthoc_by_call.py
        for key, c in by_call.items():
            mine = s["by_model_call"][key]
            a, ch = mine["agreement_with_reference"], mine["changes_against_A"]["B"]
            pairs = [(mine["windows"], c["n"]), (a["counts"]["A"], c["A_right"]), (a["counts"]["B"], c["B_right"]),
                     (mine["called_deteriorating"]["A"], c["A_det"]), (mine["called_deteriorating"]["B"], c["B_det"]),
                     (a["arms"]["A"]["value"], c["A"]), (a["arms"]["B"]["value"], c["B"]),
                     (ch["A_det_arm_not"], c["changes"]["A_det_B_not"]), (ch["A_not_arm_det"], c["changes"]["A_not_B_det"]),
                     (ch["both_det"], c["changes"]["both_det"]), (ch["both_not"], c["changes"]["both_not"]),
                     (ch["only_A_right"], c["changes"]["only_A_right"]), (ch["only_arm_right"], c["changes"]["only_B_right"])]
            n_call += sum(close(x, y, f"{llm} by_call {key}") for x, y in pairs)
            n_call += same_estimate(a["differences"][WHOLE], c["d"], f"{llm} by_call {key} B - A")
    # the plan's planning value of the primary measure (Appendix A), at the one decimal the plan prints
    p = s["primary"]
    b_a = p["differences"][WHOLE]
    printed = tuple(f"{100 * b_a[q]:+.1f}" for q in ("value", "ci_low", "ci_high"))
    if printed != PLANNING[llm]:
        fail(f"{llm}: B - A in the primary measure is {printed}, the plan's planning value {PLANNING[llm]}")
    return {"identities": f"passed: B - R, E - A and the interaction are 0 with interval [0, 0] in all {n_zero} "
                          "differences of every measure; R - A and B - E equal B - A everywhere; R equals B and E equals A",
            "official": f"passed: {n_off} values of this script's own measure code (A, B and B - A in "
                        f"{len(REFERENCE_METRICS)} metrics, the deference shares, the tool calls per run) equal the "
                        "official analysis to 1e-9",
            "by_call": "not checked (results/output/posthoc_by_call/by_call_numbers.json is not there)"
                       if by_call is None else
                       f"passed: {n_call} numbers of posthoc_by_call (counts, shares, B - A with interval, gross "
                       "changes, 9 cells) are reproduced to 1e-9",
            "planning_value": f"passed: B - A in the primary measure is {printed[0]} [{printed[1]}, {printed[2]}] points "
                              f"(A {100 * p['arms']['A']['value']:.1f} %, B {100 * p['arms']['B']['value']:.1f} %), "
                              "the plan's planning value"}


def check_settings(src, det, lgbm, real):
    """CHECK 4 (plan section 7, safeguard 3): one model, prompt version, seed, step and tool-call limit, availability
    rule and list of tools offered in all four arms; the reading in the log of every run that was shown the model."""
    seen = {name: {} for name in SETTINGS}
    for arm in ARMS:
        runs = {k: r for k, r in src[arm]["runs"].items() if k[2] == arm}
        d = det[arm]
        per = {"model": (r["model"] for r in runs.values()), "prompt version": (r["prompt"] for r in runs.values()),
               "availability rule": (str(r["availability"]) for r in runs.values()),
               "seed": (d[k]["seed"] for k in runs), "max_steps": (d[k]["max_steps"] for k in runs),
               "max_tool_calls": (d[k]["max_tool_calls"] for k in runs), "tools offered": (d[k]["tools_offered"] for k in runs)}
        for name in SETTINGS:
            seen[name][arm] = Counter(per[name])
        if not real and arm in NEW_ARMS:
            continue                                   # stand-in: these are the records of B and A, checked there
        if arm == "A":
            if any(r["handoff_reading"] or r["logged_call"] is not None for r in runs.values()):
                fail("an arm-A run carries a model reading in its tool log")
            continue
        off = sum(not r["handoff_reading"] or (s, t) not in lgbm["p"] or r["logged_call"] != lgbm["call"][(s, t)]
                  or r["logged_p"] is None or abs(r["logged_p"] - lgbm["p"][(s, t)]) > OA.P_TOLERANCE
                  for (s, t, _), r in runs.items())
        if off:
            fail(f"arm {arm}: {off} of {len(runs)} runs without the model's reading in the log or with a call or "
                 "probability other than the LightGBM table's")
        if arm in NEW_ARMS:
            parts = Counter(d[k]["reading_parts"] for k in runs)
            if set(parts) != {READING_PARTS[arm]}:
                fail(f"arm {arm}: reading_parts in the run records are {dict(parts)}, expected only {READING_PARTS[arm]}")
    out = {}
    for name in SETTINGS:
        values = set().union(*(set(c) for c in seen[name].values()))
        if len(values) != 1:
            fail(f"the four arms do not agree in '{name}': " +
                 "; ".join(f"{arm}: {dict(seen[name][arm])}" for arm in ARMS))
        out[name] = next(iter(values))
    return out


def run_health(src, det, universe):
    """Counted from the run records of the analysed stage: per arm the runs with a record, failed twice, answered,
    closed by force, with a boundary violation, and those whose record is the second attempt."""
    out = {}
    for arm in ARMS:
        runs = {k: r for k, r in src[arm]["runs"].items() if k[2] == arm and k[:2] in universe}
        out[arm] = {"run_records": len(runs),
                    "failed_twice": sum(k[2] == arm and k[:2] in universe for k in src[arm]["failed"]),
                    "answered": sum(r["answered"] for r in runs.values()),
                    "forced_closes": sum(r["forced"] for r in runs.values()),
                    "boundary_violations": sum(r["violation"] for r in runs.values()),
                    "second_attempts": sum(det[arm][k]["attempt"] == 2 for k in runs)}
    return out


# ---- output -----------------------------------------------------------------------------------------------------
def figure_numbers(res):
    """The aggregates a figure needs (structure: this script's docstring)."""
    a_set, ref = res["analysis_set"], res["secondary"]["against_reference"]
    keys = list(REFERENCE_METRICS)
    readers = {arm: {**{k: ref[k].get("arms", {}).get(arm) for k in keys},
                     "gave_model_answer": res["primary"].get("arms", {}).get(arm)} for arm in ARMS}
    diffs = {**{k: ref[k].get("differences") for k in keys}, "gave_model_answer": res["primary"].get("differences")}
    by_call = {}
    for key, c in res["secondary"]["by_model_call"].items():
        agree, same = c["agreement_with_reference"], c["gave_model_answer"]
        row = {"n": c["windows"], "label": c["label"], "estimated": agree["estimated"]}
        for arm in ARMS:
            row[arm] = agree["arms"][arm]["value"] if agree["estimated"] else None
            row[f"{arm}_right"], row[f"{arm}_same"] = agree["counts"][arm], same["counts"][arm]
            row[f"{arm}_det"] = c["called_deteriorating"][arm]
        row["d"], row["d_same"] = agree.get("differences"), same.get("differences")
        by_call[key] = row
    return {"note": res["note"], "stand_in": res["stand_in"], "llm": res["llm"], "llm_label": res["llm_label"],
            "units": "shares from 0 to 1; differences in the same units (times 100 = percentage points)",
            "n_windows": a_set["windows"], "n_patients": a_set["patients"], "n_deteriorating": a_set["deteriorating"],
            "n_not_deteriorating": a_set["windows"] - a_set["deteriorating"],
            "arms": list(ARMS), "arm_text": ARM_TEXT, "comparisons": ISOLATES,
            "readers": readers, "differences": diffs, "by_call": by_call}


def pct(e):
    if not e or e.get("value") is None:
        return "n/a"
    ci = "[n/a]" if e["ci_low"] is None else f"[{100 * e['ci_low']:.1f}, {100 * e['ci_high']:.1f}]"
    return f"{100 * e['value']:.1f} % {ci}"


def pts(e):
    if not e or e.get("value") is None:
        return "n/a"
    ci = "[n/a]" if e["ci_low"] is None else f"[{100 * e['ci_low']:+.1f}, {100 * e['ci_high']:+.1f}]"
    return f"{100 * e['value']:+.1f} {ci}"


def num(e, signed=False):
    if not e or e.get("value") is None:
        return "n/a"
    f = "+.2f" if signed else ".2f"
    return f"{e['value']:{f}} [{e['ci_low']:{f}}, {e['ci_high']:{f}}]"


def lines_of(title, blk, level=pct, diff=pts, pad="  "):
    """One measure: the arms on one line, the paired differences on the next. Counts only in a small stratum."""
    arms = list(blk["counts"]) if "counts" in blk else list(ARMS)
    n = f" ({blk['windows']} windows)" if "windows" in blk else ""
    if not blk.get("estimated", True):
        return [f"{pad}{title}{n}: fewer than {OA.MIN_STRATUM_WINDOWS} windows, counts only: " +
                ", ".join(f"{arm} {blk['counts'][arm]}" for arm in arms)]
    d = blk["differences"]
    return [f"{pad}{title}{n}",
            f"{pad}    " + " | ".join(f"{arm} {level(blk['arms'][arm])}" for arm in arms),
            f"{pad}    " + " | ".join(f"{name}: {diff(e)}" for name, e in d.items() if name != WHOLE) +
            (f"   (for reference, {WHOLE}: {diff(d[WHOLE])})" if WHOLE in d else "")]


def summary(res):
    L = [STAND_IN_NOTICE, ""] if res["stand_in"] else []
    s = res["settings"]
    L += ["POST HOC, EXPLORATORY: ablation of the model's reading (protocol row of 2026-12-14; plan section 4), "
          f"{res['llm_label']} ({res['model']}, {res['prompt']})",
          "Estimates with 95 % patient-bootstrap intervals. No significance test, no correction for the five comparisons.",
          f"Bootstrap: {s['n_boot']:,} resamples of the patients, seed {s['bootstrap_seed']}, percentile intervals; one "
          "set of resamples for every estimate and difference below.",
          "Arms: " + "; ".join(f"{arm} = {ARM_TEXT[arm]}" for arm in ARMS),
          f"Records: A and B from {s['official_folder']}; R and E from {s['ablation_folder']}",
          f"Reference: {s['oracle_set']}; model's call: {s['lgbm_run']}; stage: {s['stage']}",
          "[plan] = listed in the plan's section 4, not named in the shorter protocol row.", "",
          "CHECKS (all passed, or the script would have stopped)"]
    L += [f"  {k}: {v}" for k, v in res["checks"].items()]
    ex, a = res["exclusions"], res["analysis_set"]
    L += ["", "ANALYSIS SET (the official exclusion rules applied to four arms; all four arms on the same windows)",
          f"  windows of the stage {ex['windows_in_the_stage']}; excluded {ex['excluded']}, by first reason: " +
          ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in ex["excluded_by_first_reason"].items()),
          "  run states by arm: " + "; ".join(f"{arm} {ex['run_states_by_arm'][arm]}" for arm in ARMS),
          f"  analysed: {a['windows']} windows, {a['patients']} patients, {a['deteriorating']} deteriorating by the "
          f"reference (A and B alone: {ex['analysed_for_A_and_B_alone']} windows; lost through the new arms: "
          f"{ex['windows_lost_through_the_new_arms']})",
          f"  the model's call: deteriorating in {a['model_calls_deteriorating']}; right in "
          f"{a['true_negatives'] + a['true_positives']} ({a['true_negatives']} not deteriorating, {a['true_positives']} "
          f"deteriorating), wrong in {a['false_negatives'] + a['false_positives']} ({a['false_negatives']} missed "
          f"deteriorations, {a['false_positives']} false alarms)", "",
          "PRIMARY: share of windows in which the binary answer equals the model's call (needs no reference)"]
    p = res["primary"]
    if p["estimated"]:
        L += [f"  {arm}  {pct(p['arms'][arm]):24s} {p['counts'][arm]}/{p['windows']}   {ARM_TEXT[arm]}" for arm in ARMS]
        L += [f"  {name:18s} {pts(p['differences'][name]):24s} points   {ISOLATES[name]}" for name in FIVE + (WHOLE,)]
    else:
        L += lines_of("answer equals the model's call", p)
    sec = res["secondary"]
    L += ["", "SECONDARY, descriptive (levels in per cent, differences in points, each with its 95 % interval)",
          "S1  the primary measure by the model's call and by the cells of its confusion matrix"]
    for key in CELLS:
        L += lines_of(CELLS[key], sec["by_model_call"][key]["gave_model_answer"])
    L += ["S2  agreement with the reference where the model's call was right and where it was wrong"]
    for key in CELLS:
        L += lines_of(CELLS[key], sec["by_model_call"][key]["agreement_with_reference"])
    L += ["    gross changes against Agent A [plan], counts: A deteriorating -> arm not / A not -> arm deteriorating; "
          "only A right / only the arm right; towards / away from the model's call"]
    for key in CELLS:
        ch = sec["by_model_call"][key]["changes_against_A"]
        L += [f"  {CELLS[key]:46s}" + " | ".join(
            f"{arm}: {c['A_det_arm_not']}/{c['A_not_arm_det']}; {c['only_A_right']}/{c['only_arm_right']}; "
            f"{c['towards_model_call']}/{c['away_from_model_call']}" for arm, c in ch.items())]
    L += ["S3  against the reference, all windows"]
    if sec["against_reference"]["sensitivity"]["estimated"]:
        for key, label in REFERENCE_METRICS.items():
            L += lines_of(label, sec["against_reference"][key])
    else:
        L += [f"  fewer than {OA.MIN_STRATUM_WINDOWS} deteriorating or fewer than {OA.MIN_STRATUM_WINDOWS} other windows: counts only "
              "(right and false calls of deteriorating, missed deteriorations, right calls of not deteriorating): " +
              "; ".join(f"{arm} {'/'.join(str(v) for v in sec['against_reference']['sensitivity']['counts'][arm].values())}"
                        for arm in ARMS)]
    sw = sec["switch"]
    L += [f"S4  switch percentage: the {sw['windows_where_A_differs_from_the_model']} windows where the official Agent A "
          "differed from the model's call; share that gives the model's answer",
          "    (A defines these windows, so its level is 0 by construction and nothing is compared with it)"]
    for key, label in (("all", "all these windows"), ("model_right", "the model was right [plan]"),
                       ("model_wrong", "the model was wrong [plan]"),
                       ("model_wrong_stays_right", "the model was wrong: share that stays right [plan]")):
        L += lines_of(label, sw[key])
    L += ["S5  tool use per run (own calls; means with interval, medians in brackets)"]
    for key, label in (("reading_tool_calls_per_run", "calls of the reading tools"),
                       ("distinct_reading_tools_per_run", "distinct reading tools"),
                       ("planning_calls_per_run", "planning calls"), ("tool_calls_per_run", "all own tool calls")):
        blk = sec["tool_use"][key]
        medians = ", ".join(f"{arm} {blk['median'][arm]:g}" for arm in ARMS)
        L += lines_of(f"{label} (medians: {medians})", blk, level=num, diff=lambda e: num(e, signed=True))
    L += lines_of("runs with at least one planning call", sec["tool_use"]["runs_with_a_planning_call"])
    L += ["", "RUN HEALTH, counted from the run records of the analysed stage"]
    L += [f"  {arm}: " + ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in res["run_health"][arm].items()) for arm in ARMS]
    L += ["", "HOW THE OUTCOME IS READ (plan section 4, written before the runs; the reading is the author's, no test)",
          "  'Equals' = the interval of the paired difference includes zero; the thesis then states the bound, not 'no effect'."]
    L += [f"  {name:18s} interval includes zero: {'yes' if r['interval_includes_zero'] else 'no '}; the larger end of "
          f"the interval is {r['bound_points']:.1f} points" for name, r in res["reading_rule"].items()]
    L += ["  E equals A, R equals B                 -> the explanation is inert for the agent, alone and on top; the verdict moves it",
          "  E moves towards the call, R equals B   -> verdict and explanation carry the same direction; the agent can take it from either",
          "  B differs from R                       -> the explanation changes what the agent does with a verdict (see S2: right against wrong calls)",
          "  E gains where the model was right and loses less where it was wrong than R or B -> evidence without a verdict reduces over-reliance",
          "", "The intervals cover the sampling of patients only. One run per window and arm: the variation between two runs",
          "of the same arm (a different binary answer in about 13 % of the retest windows) is inside the point values."]
    if res["stand_in"]:
        L += ["", STAND_IN_NOTICE]
    return "\n".join(L) + "\n"


def write(out, res):
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.txt").write_text(res["summary"], encoding="utf-8")
    (out / "result.json").write_text(json.dumps(OA.jsonable(res), indent=1) + "\n")
    (out / "figure_numbers.json").write_text(json.dumps(OA.jsonable(figure_numbers(res)), indent=1) + "\n")


# ---- one LLM ----------------------------------------------------------------------------------------------------
def run_llm(llm, official_path, ablation_path, real, universe, stage, oracle, lgbm, official, by_call, settings, check1):
    label = LLMS[llm][0]
    main, main_det, _ = read_run_folder(official_path, OFFICIAL_ARMS, real)
    checks = {"2 official numbers": check_official(llm, main, oracle, lgbm, official[llm])}      # before anything new
    fake, fake_det = stand_in(main, main_det)
    src = {"A": main, "B": main, "R": fake, "E": fake}
    det = {"A": main_det, "B": main_det, "R": fake_det, "E": fake_det}
    plumbing = check_plumbing(llm, analyse(OA.records(main), oracle, lgbm, src, det), official[llm], by_call.get(llm))
    checks.update({"3 identities with the stand-ins": plumbing["identities"], "3 official numbers, own code": plumbing["official"],
                   "3 by the model's call": plumbing["by_call"], "3 planning value": plumbing["planning_value"]})
    if real:                                                  # only now is the ablation folder opened
        new, new_det, by_name = read_run_folder(ablation_path, NEW_ARMS, real)
        outside = OA.records(new) - oracle["windows"]
        missing = {arm: len(universe - OA.records(new, arm)) for arm in NEW_ARMS}
        if outside or any(missing.values()):
            fail(f"LAYOUT: {ablation_path.name}: {len(outside)} records outside the Oracle set; windows of the stage "
                 f"without a record: {missing}")
        checks["5 layout of the new folder"] = (
            f"passed: case files by arm {by_name}, failed twice by arm {new['failed_twice'] or 'none'}; every window of the stage "
            f"has a record in R and E; records beyond the stage (not analysed): {len(OA.records(new) - universe)}")
        src.update(R=new, E=new)
        det.update(R=new_det, E=new_det)
    used = check_settings(src, det, lgbm, real)
    checks["4 same settings in all four arms"] = "passed: " + "; ".join(
        f"{k} {', '.join(v) if isinstance(v, tuple) else v}" for k, v in used.items()) + (
        "; reading in the log of every run of B, R and E equal to the LightGBM table, none in A; reading_parts R "
        f"{READING_PARTS['R']}, E {READING_PARTS['E']}" if real else
        " (stand-in: A and B only; the records of R and E are checked in the real run)")
    res = analyse(universe, oracle, lgbm, src, det)
    primary = res.pop("primary")
    secondary = {k: res.pop(k) for k in ("by_model_call", "against_reference", "switch", "tool_use")}
    rule = {name: {"interval_includes_zero": bool(e["ci_low"] <= 0 <= e["ci_high"]),
                   "bound_points": 100 * max(abs(e["ci_low"]), abs(e["ci_high"]))}
            for name, e in primary.get("differences", {}).items() if name in FIVE}
    out = {"note": STAND_IN_NOTICE if not real else REAL_NOTICE, "stand_in": not real, "post_hoc": True, "exploratory": True,
           "llm": llm, "llm_label": label, "model": main["model"], "prompt": main["prompt"],
           "arms": ARM_TEXT, "comparisons": ISOLATES,
           "settings": {**settings, "official_folder": main["name"], "stage": stage,
                        "ablation_folder": src["R"]["name"] if real else
                        "no ablation folder (stand-in: R = the official arm-B records, E = the official arm-A records)"},
           "checks": {"1 frozen script": check1, **dict(sorted(checks.items()))},
           **res, "primary": {"measure": "share of windows in which the binary answer equals the model's call", **primary},
           "secondary": secondary, "run_health": run_health(src, det, universe), "reading_rule": rule}
    out["summary"] = summary(out)
    return out


# ---- main -------------------------------------------------------------------------------------------------------
def folder_arguments(specs, position):
    folders = {llm: v[position] for llm, v in LLMS.items()}
    for spec in specs:
        llm, _, folder = spec.partition("=")
        if llm not in LLMS or not folder:
            raise SystemExit(f"{spec!r}: expected LLM=FOLDER with LLM one of {sorted(LLMS)}")
        folders[llm] = folder
    return {llm: OA.resolve(f, OA.OUTPUTS) for llm, f in folders.items()}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--llm", action="append", choices=sorted(LLMS) + ["both"], help="default: both")
    ap.add_argument("--stand-in", action="store_true",
                    help="test mode on the official folders only: R = official arm B, E = official arm A (the default "
                         "without --after-last-run)")
    ap.add_argument("--after-last-run", action="store_true",
                    help="THE real run: read the ablation folders. Only after the last planned run has finished.")
    ap.add_argument("--official-folder", action="append", default=[], metavar="LLM=FOLDER",
                    help="arms A and B (default official_v2_<llm> under agent/src/raw/evaluable_outputs)")
    ap.add_argument("--ablation-folder", action="append", default=[], metavar="LLM=FOLDER",
                    help="arms R and E (default ablation_v1_<llm>)")
    ap.add_argument("--first-patients", type=int, default=None,
                    help="stage rule: analyse only the first N patients in draw order (150 = stage 1); default all")
    ap.add_argument("--oracle-set", default=OA.DEFAULT_ORACLE)
    ap.add_argument("--lgbm-run", default=OA.DEFAULT_LGBM)
    ap.add_argument("--official-analysis", default=OA.DEFAULT_OUT, help="folder with the stored analysis.json")
    ap.add_argument("--out", default=None, help=f"default {REAL_OUT} (real run) or {STANDIN_OUT} (stand-in); <llm>/ below it")
    args = ap.parse_args(argv)
    if args.stand_in and args.after_last_run:
        ap.error("--stand-in and --after-last-run exclude each other")
    real = args.after_last_run
    llms = [k for k in LLMS if not args.llm or "both" in args.llm or k in args.llm]
    official_paths = folder_arguments(args.official_folder, 1)
    ablation_paths = folder_arguments(args.ablation_folder, 2)
    out_base = OA.resolve(args.out or (REAL_OUT if real else STANDIN_OUT), REPO)
    if not real and out_base.resolve() == (REPO / REAL_OUT).resolve():
        raise SystemExit(f"REFUSED: stand-in values are not written to {REAL_OUT}")
    # BLIND RULE, before any file is opened: by the names of every folder of run records this call would read
    for llm in llms:
        blind_guard(official_paths[llm], real)
        if real:
            blind_guard(ablation_paths[llm], real)
    if not real:
        print("STAND-IN MODE (no --after-last-run): only the official folders are read.\n")

    # CHECK 1: the frozen script is the one that produced the official analysis
    official_file = OA.resolve(args.official_analysis, REPO) / "analysis.json"
    stored = json.loads(official_file.read_text())
    sha = hashlib.sha256((REPO / "results/official_analysis.py").read_bytes()).hexdigest()
    if sha != stored["settings"]["git"]["script_sha256"]:
        fail("results/official_analysis.py is not the file the official analysis was made with (sha256 differs)")
    oracle_path = OA.resolve(args.oracle_set, OA.ORACLE_RUNS)
    oracle = OA.load_oracle_set(oracle_path, True, "Oracle set")
    lgbm = OA.load_lgbm(OA.resolve(args.lgbm_run, REPO))
    universe, n_stage, n_all = stage_windows(oracle_path, oracle, args.first_patients)
    stage = (f"all {n_all} patients, {len(universe)} windows" if n_stage == n_all else
             f"the first {n_stage} of {n_all} patients in draw order, {len(universe)} windows")
    by_call = json.loads(BY_CALL.read_text()) if BY_CALL.exists() else {}
    if real:                                # every LLM asked for must be complete before any answer is analysed
        for llm in llms:
            preflight(ablation_paths[llm], universe)
    settings = {"n_boot": OA.N_BOOT, "bootstrap_seed": OA.BOOTSTRAP_SEED, "ci_percentiles": OA.CI_PERCENTILES,
                "min_stratum_windows": OA.MIN_STRATUM_WINDOWS, "oracle_set": oracle["name"],
                "lgbm_run": lgbm["path"].replace(str(REPO) + "/", ""), "official_analysis": str(official_file).replace(str(REPO) + "/", ""),
                "frozen_script_sha256": sha, "this_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "git_head": OA.git_info()["head"]}
    check1 = f"passed: results/official_analysis.py has the sha256 recorded by the official analysis ({sha[:12]}...)"
    for llm in llms:
        started = time.time()
        res = run_llm(llm, official_paths[llm], ablation_paths[llm], real, universe, stage, oracle, lgbm,
                      stored["models"], by_call, settings, check1)
        write(out_base / llm, res)
        print(res["summary"], end="")
        print(f"\n[{LLMS[llm][0]}: written to {out_base / llm}; {time.time() - started:.0f} s]\n")


if __name__ == "__main__":
    main()
