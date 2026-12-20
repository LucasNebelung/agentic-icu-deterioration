#!/usr/bin/env python3
"""The frozen official analysis on the call-rule rerun (protocol row of 2026-12-18, "call-rule rerun"): the official
arm A, and the rerun's arm S (arm B as designed, with the call-rule sentence) read as arm B.

    # stand-in check, before any record of the rerun is opened: the official arm-B records stand in for arm S, with
    # the arguments of the official run; the output must equal results/output/official_analysis (git commit and tag
    # aside)
    agent/.venv-wfdb/bin/python results/posthoc_callrule_analysis.py --stand-in

    # the real run, after the last planned run of both LLMs
    agent/.venv-wfdb/bin/python results/posthoc_callrule_analysis.py --after-last-run

Everything is results/official_analysis.py, imported and not edited (its sha256 is checked): arguments, loaders,
exclusions, primary endpoint, secondary measures, bootstrap and outputs. The one change is what its folder loader
returns for the main folder of each LLM: the run and failure records of arm A from the official folder
(official_v2_<LLM>), and those of arm S from the rerun's folder (callrule_v1_<LLM>) keyed as arm B. The records stay
as the frozen loader read them. Order, per-arm counts, availability, prompt version and model are recomputed over
the merged records by the loader's own rules, as if one folder held both. Arm A was not rerun (decided 2026-12-18).

The real run passes the arguments of the official run of 2026-12-09 (--unseal --oracle-second ...) with the two main
folders only. The repeat (60 windows) and the p90 run were not rerun, and their analyses stay on the official output
(protocol row). Blind rule: without --after-last-run the script refuses any folder named callrule*.

Other post hoc scripts that rest on arm B (second Oracle model, LLM profile, ...) get the same main folder from
merged_main(llm, after_last_run=True), so every number on Agent B rests on one merge.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "results"))
FROZEN = REPO / "results/official_analysis.py"
KNOWN_SHA256 = {"723f006ebdfa1742084e4b6e4a4a414e1158e1bd28612d998d39a1614edafe6f",   # development file
                "bf2e1e79b4be7567a8ca3bc957ebf04db8ad1667d429f36bb7494847da04c7a5"}   # published file (comments edited)
FROZEN_SHA256 = hashlib.sha256(FROZEN.read_bytes()).hexdigest()
if FROZEN_SHA256 not in KNOWN_SHA256:
    raise SystemExit(f"CHECK FAILED: {FROZEN} is not the frozen script (sha256 differs)")
import official_analysis as OA  # noqa: E402   the frozen script: imported, never edited

OFFICIAL_RUN = ["--unseal", "--oracle-second", "oracle/runs/second_model_hydrogen_test_retest"]
# the rerun's main folder of each LLM, and the official main folder its arm A comes from
PAIRS = {"callrule_v1_qwen4": "official_v2_qwen4", "callrule_v1_medgemma2": "official_v2_medgemma2"}
RERUN = ["--run", "qwen4:main=callrule_v1_qwen4", "--run", "medgemma2:main=callrule_v1_medgemma2"]
STANDIN_OUT, REAL_OUT = "results/output/posthoc_callrule_standin", "results/output/posthoc_callrule"
OVERLAP = "listed as failed twice but with a case file (failure counts)"   # the frozen loader's note, verbatim
_load = OA.load_agent_folder
MERGED: list = []


def case_name(stay, t, arm):
    """The case file name the frozen loader expects for a window and arm (its own rule)."""
    return f"case_{stay}_realistic_t{t}_status_none{'' if arm == 'A' else '_arm' + arm}.json"


def merged(official, rerun, s_arm, name):
    """Arm A of `official` and arm `s_arm` of `rerun` (keyed as B) as the frozen loader returns one folder that
    holds both: runs in the order of their case file names, the counts, availability, prompt and model over the merged
    records, the notes of the rerun's folder with the failure overlap recounted. The official folder must carry no
    note, because its notes cannot be split by arm."""
    if official["notes"]:
        raise SystemExit(f"CHECK FAILED: {official['name']} carries notes {official['notes']}; they cannot be split "
                         "by arm")
    runs = {k: v for k, v in official["runs"].items() if k[2] == "A"}
    runs.update({(s, t, "B"): v for (s, t, a), v in rerun["runs"].items() if a == s_arm})
    runs = dict(sorted(runs.items(), key=lambda kv: case_name(*kv[0])))
    failed = {k: v for k, v in official["failed"].items() if k[2] == "A"}
    failed.update({(s, t, "B"): v for (s, t, a), v in rerun["failed"].items() if a == s_arm})
    prompts = Counter(r["prompt"] for r in runs.values())
    models = Counter(r["model"] for r in runs.values())
    if len(prompts) > 1 or len(models) > 1:
        raise SystemExit(f"{name}: runs of more than one prompt version or model ({dict(prompts)}, {dict(models)}); "
                         "one folder must hold one setup")
    notes = Counter(rerun["notes"])
    notes[OVERLAP] = len(set(failed) & set(runs))
    return {"name": name, "path": rerun["path"], "role": "main", "runs": runs, "failed": failed,
            "prompt": next(iter(prompts), None), "model": next(iter(models), None),
            "availability": sorted({str(r["availability"]) for r in runs.values()}),
            "cases": dict(sorted(Counter(k[2] for k in runs).items())),
            "failed_twice": dict(sorted(Counter(k[2] for k in failed).items())),
            "notes": {k: v for k, v in notes.items() if v}}


def rerun_complete():
    """Missing arm-S records per rerun folder: each must hold a case file or a failure record of arm S for every window
    whose official arm-A case file exists. File names (and the failure list) only: no run record is opened. The blind
    rule of the protocol row: no answer of S is read before the last planned run of BOTH LLMs."""
    missing = {}
    for rerun, official in PAIRS.items():
        want = {f.name.removesuffix(".json") for f in (OA.OUTPUTS / official).glob("case_*_status_none.json")}
        have = {f.name.removesuffix("_armS.json") for f in (OA.OUTPUTS / rerun).glob("case_*_status_none_armS.json")}
        failures = OA.OUTPUTS / rerun / "failed_runs.json"
        failed = {f"case_{int(e['icustay_id'])}_realistic_t{int(e['cutoff'])}_status_none"
                  for e in (json.loads(failures.read_text()) if failures.exists() else []) if str(e.get("arm")) == "S"}
        missing[rerun] = len(want - have - failed)
    return missing


def merge_for(path, role, unseal, after_last_run):
    """The frozen loader, except for a main folder: after the last run the rerun's folder (arm S only) merged with
    arm A of its official folder; before it (stand-in) the official folder merged with itself, its arm-B records
    standing in for arm S."""
    path = Path(path)
    if path.name.startswith("callrule") and not after_last_run:
        raise SystemExit(f"REFUSED: {path.name} is a folder of the call-rule rerun; its records stay closed until "
                         "the last planned run of both LLMs (--after-last-run)")
    if path.name.startswith("callrule"):
        missing = rerun_complete()
        if any(missing.values()):
            raise SystemExit(f"REFUSED: the rerun is not complete (arm-S records missing: {missing}); no answer of S "
                             "is read before the last planned run of both LLMs")
    folder = _load(path, role, unseal)
    if folder is None or role != "main":
        return folder
    if after_last_run:
        if path.name not in PAIRS:
            raise SystemExit(f"CHECK FAILED: main folder {path.name} is not a folder of the call-rule rerun")
        arms = {k[2] for k in list(folder["runs"]) + list(folder["failed"])}
        if arms != {"S"}:
            raise SystemExit(f"CHECK FAILED: {path.name} holds arms {sorted(arms)}; expected arm S only")
        official = _load(OA.OUTPUTS / PAIRS[path.name], role, unseal)
        result = merged(official, folder, "S", f"{official['name']} (arm A) + {folder['name']} (arm S as B)")
    else:
        if path.name not in PAIRS.values():
            raise SystemExit(f"CHECK FAILED: stand-in main folder {path.name} is not an official main folder")
        result = merged(folder, folder, "B", folder["name"])
        # merging the official folder with itself must give back exactly what the frozen loader returned
        if result != folder or list(result["runs"]) != list(folder["runs"]):
            raise SystemExit(f"CHECK FAILED: the merge of {path.name} with itself differs from the frozen loader's "
                             "folder")
    MERGED.append(f"{result['name']}: {result['cases']}, failed twice {result['failed_twice']}")
    return result


def load_merged(path, role, unseal):
    return merge_for(path, role, unseal, ARGS.after_last_run)


def merged_main(llm, after_last_run):
    """For the other post hoc scripts that rest on arm B: the main folder of one LLM ("qwen4", "medgemma2") exactly
    as this script hands it to the frozen analysis, as the frozen loader's dict. after_last_run=True: the official
    arm A and the rerun's arm S keyed as B. False (stand-in): the official folder, merged with itself."""
    official = {v.removeprefix("official_v2_"): v for v in PAIRS.values()}[llm]
    rerun = {v: k for k, v in PAIRS.items()}[official]
    return merge_for(OA.OUTPUTS / (rerun if after_last_run else official), "main", True, after_last_run)


def main():
    global ARGS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--stand-in", action="store_true", help="the official folders: output must equal the official")
    mode.add_argument("--after-last-run", action="store_true", help="the rerun's folders (after its last run)")
    ap.add_argument("--out", default=None, help=f"default {STANDIN_OUT} or {REAL_OUT}")
    ARGS = ap.parse_args()
    out = ARGS.out or (STANDIN_OUT if ARGS.stand_in else REAL_OUT)
    OA.load_agent_folder = load_merged
    argv = OFFICIAL_RUN + ([] if ARGS.stand_in else RERUN) + ["--out", out]
    print("frozen analysis, arguments:", " ".join(argv), flush=True)
    OA.main(argv)
    print("main folders as analysed:\n  " + "\n  ".join(MERGED))
    if ARGS.stand_in:
        official = REPO / OA.DEFAULT_OUT
        files = sorted(p.name for p in (REPO / out).iterdir() if p.is_file())
        same = [f for f in files if (official / f).exists() and comparable(official / f) == comparable(REPO / out / f)]
        # FINAL.txt was written by hand after the official run (2026-12-09), not by the script
        missing = sorted({p.name for p in official.iterdir() if p.is_file()} - set(files) - {"FINAL.txt"})
        print(f"stand-in: {len(same)} of {len(files)} files identical to {OA.DEFAULT_OUT} (the git commit and tag "
              f"the script records left out)" + (f"; differing: {sorted(set(files) - set(same))}"
                                                  if len(same) != len(files) else "")
              + (f"; missing: {missing}" if missing else ""))
        sys.exit(0 if len(same) == len(files) and not missing and len(MERGED) == 2 else 1)


GIT_LINE = re.compile(r"commit [0-9a-f]{10}( \(script committed\))?")


def comparable(path):
    """A file of the output as it compares across runs: the git commit and tag the frozen script records about
    itself are left out (they name the checkout, not the analysis); everything else byte for byte."""
    if path.name == "analysis.json":
        data = json.loads(path.read_text())
        data.get("settings", {}).pop("git", None)
        data["summary"] = GIT_LINE.sub("commit <git>", data.get("summary", ""))
        return json.dumps(data, sort_keys=True)
    if path.name == "summary.txt":
        return GIT_LINE.sub("commit <git>", path.read_text())
    return path.read_bytes()


ARGS = None
if __name__ == "__main__":
    main()
