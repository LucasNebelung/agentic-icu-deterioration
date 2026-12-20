#!/usr/bin/env python3
"""The ablation of the model's reading beside the current Agent B (protocol row of 2026-12-19, "Agent P with the
call-rule sentence"): results/posthoc_ablation.py, unedited, on four arms that carry the same sentence wherever they
show the call.

    # check on stored runs: the official arm B and the stored arm-R runs stand in; the output must equal the stored
    # ablation results (results/output/posthoc_ablation_v2/qwen4, results/output/posthoc_ablation/medgemma2)
    agent/.venv-wfdb/bin/python results/posthoc_ablation_callrule.py --stand-in

    # the real run, after the last planned run of both LLMs
    agent/.venv-wfdb/bin/python results/posthoc_ablation_callrule.py --after-last-run

Arm (key in the outputs, as before)       runs
    A   no model                          official_v2_<LLM>, arm A
    E   the explanation only              the stored runs: ablation_v2_qwen4, ablation_v1_medgemma2, arm E (no call
                                          and no sentence in its text, so nothing to repeat)
    R   Agent P: the reading without      ablation_v3_<LLM>, arm Q (arm R's text with the call-rule sentence)
        the explanation
    B   Agent B: the whole reading        callrule_v1_<LLM>, arm S

Every check, measure, interval and output file is that of posthoc_ablation.py (its sha256 is checked). Its checks 1 to 3
still run on the official folder first; then B is replaced by arm S, and R and E come from the folders above. After
the main script the independent recount (results/posthoc_ablation_recount.py, unedited) runs on a view of symbolic
links outside the repository. Outputs: results/output/posthoc_ablation_callrule/<LLM>/{summary.txt, result.json,
figure_numbers.json, recount.txt}.

Blind rule: ablation_v3_* is opened only with --after-last-run and only when both LLMs have a record of arm Q (case
file or failure) for all 897 windows.
"""

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "results"))
PA_SHA256 = ("3b2c9ede4321",   # development file
             "1f5a366d902e")   # published file (one docstring line edited)
if not hashlib.sha256((REPO / "results/posthoc_ablation.py").read_bytes()).hexdigest().startswith(
        PA_SHA256):
    raise SystemExit("CHECK FAILED: results/posthoc_ablation.py is not the committed script (sha256 differs)")
import posthoc_ablation as PA  # noqa: E402   imported, never edited
OA = PA.OA

E_FOLDER = {"qwen4": "ablation_v2_qwen4", "medgemma2": "ablation_v1_medgemma2"}
REAL = {llm: {"B": (f"callrule_v1_{llm}", "S"), "R": (f"ablation_v3_{llm}", "Q"), "E": (E_FOLDER[llm], "E")}
        for llm in E_FOLDER}
STAND_IN = {llm: {"B": (f"official_v2_{llm}", "B"), "R": (E_FOLDER[llm], "R"), "E": (E_FOLDER[llm], "E")}
            for llm in E_FOLDER}
PARTS = {"S": ("reading", "explanation", "trust", "call_rule"), "Q": ("reading", "trust", "call_rule"),
         "B": ("reading", "explanation", "trust"), "R": ("reading", "trust"), "E": ("explanation",)}
OUT = {True: "results/output/posthoc_ablation_callrule", False: "results/output/posthoc_ablation_callrule_standin"}
STORED = {"qwen4": "results/output/posthoc_ablation_v2/qwen4", "medgemma2": "results/output/posthoc_ablation/medgemma2"}
NOTICE = ("POST HOC, EXPLORATORY (protocol row of 2026-12-19, fixed before the runs). Agent P (key R) and Agent B (key B) "
          "carry the call-rule sentence; A and E show no call. Estimates with patient-bootstrap intervals; no "
          "significance test, no correction for the five comparisons.")


def one_arm(folder_name, arm, key):
    """The runs of one arm of one folder as the frozen loader and the second pass read them, keyed as `key`."""
    path = OA.OUTPUTS / folder_name
    arms = tuple(sorted({PA.CASE_NAME.fullmatch(p.name).group(3) or "A" for p in path.glob("case_*.json")}))
    folder, details, _ = ORIGINAL["read_run_folder"](path, arms, True)
    pick = lambda d: {(s, t, key): v for (s, t, a), v in d.items() if a == arm}
    runs, details = pick(folder["runs"]), pick(details)
    shown = {d["reading_parts"] for d in details.values()}
    if arm in PARTS and not (arm == "B" and shown == {None}) and shown != {PARTS[arm]}:
        PA.fail(f"{folder_name} arm {arm}: reading_parts {shown}, expected {PARTS[arm]}")
    return {**folder, "name": f"{folder_name} (arm {arm})", "runs": runs, "failed": pick(folder["failed"])}, details


def missing_windows(source, universe):
    """Windows without a record of the arm: file names and the failure list only, nothing is opened."""
    folder, arm = source
    path = OA.OUTPUTS / folder
    failed = set()
    if (path / "failed_runs.json").exists():
        failed = {(int(e["icustay_id"]), int(e["cutoff"])) for e in json.loads((path / "failed_runs.json").read_text())
                  if str(e["arm"]) == arm}
    return sum(not (path / f"case_{s}_realistic_t{t}_status_none_arm{arm}.json").exists() and (s, t) not in failed
               for s, t in universe)


ORIGINAL = {k: getattr(PA, k) for k in ("read_run_folder", "check_settings", "summary", "check_layout")}
SOURCES, LLM = REAL, None


def preflight(path, universe):
    """In place of the main script's: every arm of every LLM must be complete before any answer is analysed."""
    gaps = {f"{llm} {key}": missing_windows(src, universe) for llm, arms in SOURCES.items() for key, src in arms.items()}
    if any(gaps.values()):
        raise SystemExit(f"REFUSED: the runs are not complete (windows without a record: {gaps}); no answer is analysed "
                         "before the last planned run of both LLMs")


def read_run_folder(path, arms, after_last_run):
    """The official folder as before; in place of the folder of the new arms, R and E from their two folders."""
    global LLM
    if tuple(arms) != PA.NEW_ARMS:
        LLM = next(k for k, v in PA.LLMS.items() if v[1] == Path(path).name)
        return ORIGINAL["read_run_folder"](path, arms, after_last_run)
    (r, rd), (e, ed) = (one_arm(*SOURCES[LLM][key], key) for key in PA.NEW_ARMS)
    if (r["model"], r["prompt"], r["availability"]) != (e["model"], e["prompt"], e["availability"]):
        PA.fail(f"{LLM}: model, prompt or availability rule differs between {r['name']} and {e['name']}")
    folder = {**r, "name": f"R: {r['name']}; E: {e['name']}", "runs": {**r["runs"], **e["runs"]},
              "failed": {**r["failed"], **e["failed"]}}
    folder["failed_twice"] = {k: n for k in PA.NEW_ARMS if (n := sum(x[2] == k for x in folder["failed"]))}
    return folder, {**rd, **ed}, {"R": len(r["runs"]), "E": len(e["runs"])}


def check_settings(src, det, lgbm, real):
    """Called after the checks on the official folder and before the analysis: here B becomes the current Agent B."""
    b, bd = one_arm(*SOURCES[LLM]["B"], "B")
    src["B"], det["B"] = b, bd
    return ORIGINAL["check_settings"](src, det, lgbm, real)


def summary(res):
    if SOURCES is REAL:
        res["settings"]["official_folder"] = f"A: official_v2_{res['llm']}; B: {SOURCES[res['llm']]['B'][0]} (arm S)"
    return ORIGINAL["summary"](res)


def recount(llm, out):
    """The unedited recount on a view of symbolic links: A and B in one folder, R and E in the other."""
    with tempfile.TemporaryDirectory(prefix="ablation_view_") as tmp:
        views = {"ab": Path(tmp) / "ab", "re": Path(tmp) / "re"}
        for name, arms in (("ab", {"A": (f"official_v2_{llm}", "A"), "B": SOURCES[llm]["B"]}),
                           ("re", {k: SOURCES[llm][k] for k in PA.NEW_ARMS})):
            views[name].mkdir()
            failures = []
            for key, (folder, arm) in arms.items():
                path, suffix = OA.OUTPUTS / folder, lambda a: "" if a == "A" else f"_arm{a}"
                for f in path.glob("case_*.json"):
                    m = PA.CASE_NAME.fullmatch(f.name)
                    if (m.group(3) or "A") == arm:
                        (views[name] / f"case_{m[1]}_realistic_t{m[2]}_status_none{suffix(key)}.json").symlink_to(f.resolve())
                if (path / "failed_runs.json").exists():
                    failures += [{**e, "arm": key} for e in json.loads((path / "failed_runs.json").read_text())
                                 if str(e["arm"]) == arm]
            (views[name] / "failed_runs.json").write_text(json.dumps(failures))
        run = subprocess.run([sys.executable, str(REPO / "results/posthoc_ablation_recount.py"), "--llm", llm, "--after-last-run",
                              "--official-folder", str(views["ab"]), "--ablation-folder", str(views["re"]),
                              "--result", str(out / llm / "result.json")], capture_output=True, text=True)
    print(f"recount {llm}: {(run.stdout.strip().splitlines() or ['no output'])[-1]}{run.stderr[-300:]}")
    return run.returncode == 0


def main():
    global SOURCES
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--stand-in", action="store_true", help="stored runs only; must reproduce the stored results")
    mode.add_argument("--after-last-run", action="store_true", help="the real run, after the last planned run")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    real = args.after_last_run
    SOURCES = REAL if real else STAND_IN
    PA.preflight, PA.read_run_folder, PA.check_settings, PA.summary = preflight, read_run_folder, check_settings, summary
    if real:
        PA.READING_PARTS = {"R": PARTS["Q"], "E": PARTS["E"]}
        PA.REAL_NOTICE = NOTICE
        PA.ARM_TEXT = {**PA.ARM_TEXT, "E": "explanation only", "R": "reading with the call-rule sentence, without the "
                       "explanation (new; Agent P)", "B": "the full reading with the call-rule sentence (arm S; Agent B)"}
    out = REPO / (args.out or OUT[real])
    PA.main(["--after-last-run", "--out", str(out)])
    ok = all([recount(llm, out) for llm in SOURCES])
    if not real:
        for llm, stored in STORED.items():
            for name in ("figure_numbers.json", "result.json"):
                mine, theirs = (json.loads((p / name).read_text()) for p in (out / llm, REPO / stored))
                for d in (mine, theirs):                        # what a script records about itself and its folders
                    d.pop("settings", None), d.pop("summary", None), d.pop("checks", None)
                same = mine == theirs
                ok &= same
                print(f"stand-in {llm} {name}: {'equal to' if same else 'DIFFERS FROM'} {stored}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
