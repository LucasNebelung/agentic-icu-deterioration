#!/usr/bin/env python3
"""The repeat extended by further test patients in steps of ten (protocol row of 2026-12-19, "the repeat extended in
steps of ten patients").

    # write (once) or check the random order of the further patients
    agent/.venv-wfdb/bin/python results/posthoc_repeat_extended.py --order
    # the --only list of the runner for blocks FIRST to LAST (1-based)
    agent/.venv-wfdb/bin/python results/posthoc_repeat_extended.py --only-list FIRST LAST
    # the real run, after the last run of both LLMs
    agent/.venv-wfdb/bin/python results/posthoc_repeat_extended.py --after-last-run

Second run of both agents (arm A, and arm S as Agent B) on the 3 agent windows of further test patients, in the folders
repeat_ext_v1_<LLM>. The patients come in one random order of the 279 test patients outside the 20 retest patients
(numpy default_rng([master seed 20261118, stream 9]); streams 1 to 8 are used in oracle/protocol/sampling_v1.json),
cut into blocks of ten. How many blocks ran depends on the clock of the VM alone. A block counts only if every one of
its runs has a record (case file or failed twice) on BOTH LLMs; counting stops at the first block that does not.

Analysed like the planned repeat, with the functions of results/posthoc_repeat_callrule.py (imported, not edited): the
20 planned patients and the counted blocks together ("llms", same structure as that script's result.json), and the
counted blocks alone ("extension_only"). The planned 60 windows alone stay in results/output/posthoc_repeat_callrule.
Every result is reported whichever way it comes out. Blind rule: no record is opened before --after-last-run.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "results"))
import posthoc_repeat_callrule as R  # noqa: E402
OA, PCA = R.OA, R.PCA

SEED, BLOCK = [20261118, 9], 10
ORDER = REPO / "oracle/protocol/repeat_extension_2026-12-19.json"
EXT = {"qwen4": "repeat_ext_v1_qwen4", "medgemma2": "repeat_ext_v1_medgemma2"}
OUT = "results/output/posthoc_repeat_extended"


def drawn_order():
    plan = json.loads((OA.ORACLE_RUNS / "official_v1_test/official_plan.json").read_text())
    patients = json.loads((OA.ORACLE_RUNS / "official_v2_test_agent/manifest.json").read_text())["patients"]
    rest = sorted(p["alias"] for p in patients if p["alias"] not in plan["retest_aliases"])
    if len(rest) != len(patients) - R.N_PATIENTS:
        R.fail(f"{len(rest)} patients outside the retest")
    return [rest[i] for i in np.random.default_rng(SEED).permutation(len(rest))]


def blocks():
    """The blocks of ten as lists of windows (alias, icustay_id, cutoff); the committed order must equal the draw."""
    order = drawn_order()
    if json.loads(ORDER.read_text())["order"] != order:
        R.fail(f"{ORDER.name} does not hold the drawn order")
    patients = {p["alias"]: p for p in json.loads(
        (OA.ORACLE_RUNS / "official_v2_test_agent/manifest.json").read_text())["patients"]}
    return [[(a, int(patients[a]["icustay_id"]), int(t)) for a in order[i:i + BLOCK]
             for t in patients[a]["window_ends_min"]] for i in range(0, len(order) - BLOCK + 1, BLOCK)]


def block_complete(block, folder):
    """Every run of the block has a record: file names and the failure list only, nothing is opened."""
    failures = folder / "failed_runs.json"
    failed = {(int(e["icustay_id"]), int(e["cutoff"]), str(e["arm"]))
              for e in (json.loads(failures.read_text()) if failures.exists() else [])}
    return all((folder / PCA.case_name(s, t, arm)).exists() or (s, t, arm) in failed
               for _, s, t in block for arm in "AS")


def counted_blocks():
    n = 0
    for block in blocks():
        if not all(block_complete(block, OA.OUTPUTS / name) for name in EXT.values()):
            break
        n += 1
    return n


def extension(name, windows, first):
    """The counted blocks of one folder: arm A, and arm S keyed as B."""
    folder = OA.load_agent_folder(OA.OUTPUTS / name, "repeat", True)
    arms = {k[2] for k in list(folder["runs"]) + list(folder["failed"])}
    if arms != {"A", "S"}:
        R.fail(f"{name} holds arms {sorted(arms)}; expected A and S")
    for part in ("runs", "failed"):
        folder[part] = {k: v for k, v in folder[part].items() if k[:2] in windows}
    second = PCA.merged(folder, folder, "S", f"{folder['name']} (arm A, arm S as B)")
    if (second["model"], second["prompt"], second["availability"]) != (first["model"], first["prompt"],
                                                                       first["availability"]):
        R.fail(f"{name}: model, prompt or availability rule differs from the first run")
    if any(OA.records(second, arm) != windows for arm in "AB"):
        R.fail(f"{name}: its windows are not those of the counted blocks")
    return second


def together(planned, ext):
    if set(planned["runs"]) & set(ext["runs"]):
        R.fail("a window stands in both the planned repeat and the extension")
    return {**planned, "name": f"{planned['name']} + {ext['name']}", "runs": {**planned["runs"], **ext["runs"]},
            "failed": {**planned["failed"], **ext["failed"]}}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--order", action="store_true")
    mode.add_argument("--only-list", nargs=2, type=int, metavar=("FIRST", "LAST"))
    mode.add_argument("--after-last-run", action="store_true")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args(argv)
    if args.order:
        if not ORDER.exists():
            ORDER.write_text(json.dumps({
                "what": "random order of the 279 test patients outside the 20 retest patients, for the extension of the "
                        "agents' repeat in blocks of ten", "rng": "numpy default_rng([20261118, 9]).permutation over the "
                "sorted aliases", "block": BLOCK, "order": drawn_order()}, indent=1) + "\n")
        print(f"{len(blocks())} whole blocks of {BLOCK} patients; {ORDER.name} equals the draw")
        return
    if args.only_list:
        first, last = args.only_list
        print(",".join(f"{a}:{t}" for b in blocks()[first - 1:last] for a, _, t in b))
        return
    planned = R.planned_windows()
    gaps = R.missing_records(planned)
    if any(gaps.values()):
        R.fail(f"the planned repeat is not complete (records missing: {gaps})")
    n = counted_blocks()
    if n == 0:
        R.fail("no block is complete on both LLMs: the repeat stays the planned 60 windows")
    extra = {(s, t) for b in blocks()[:n] for _, s, t in b}
    if extra & planned or len(extra) != 3 * BLOCK * n:
        R.fail(f"{len(extra)} further windows, expected {3 * BLOCK * n} outside the planned ones")
    oracle = OA.load_oracle_set(OA.resolve(OA.DEFAULT_ORACLE, OA.ORACLE_RUNS), True, "Oracle set")
    lgbm = OA.load_lgbm(OA.resolve(OA.DEFAULT_LGBM, REPO))
    res = {"notice": f"POST HOC: the repeat on the 20 retest patients and {n * BLOCK} further test patients "
                     f"({n} block(s) of ten), {len(planned) + len(extra)} windows",
           "frozen_sha256": PCA.FROZEN_SHA256, "blocks_counted": n, "patients": R.N_PATIENTS + n * BLOCK,
           "windows": len(planned) + len(extra), "llms": {}, "extension_only": {}}
    for llm, (official_repeat, name) in R.LLMS.items():
        first = PCA.merged_main(llm, after_last_run=True)
        ext = extension(EXT[llm], extra, first)
        both = together(R.second_run(official_repeat, name, planned, first), ext)
        for key, second, windows in (("llms", both, planned | extra), ("extension_only", ext, extra)):
            res[key][llm] = {"first_run": first["name"], "second_run_folder": second["name"],
                             **R.analyse(first, second, oracle, lgbm, windows)}
    res["summary"] = (R.summary(res) + "\nTHE FURTHER PATIENTS ALONE\n"
                      + R.summary({"notice": "", "llms": res["extension_only"]}))
    out = REPO / args.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(res, indent=1, default=str))
    (out / "summary.txt").write_text(res["summary"])
    print(res["summary"])
    print(f"written to {out}")


if __name__ == "__main__":
    main()
