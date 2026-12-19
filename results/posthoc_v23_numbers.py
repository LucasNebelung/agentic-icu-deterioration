"""POST HOC, descriptive (study protocol, row of 2026-12-17, written before this ran): three numbers for the text.

(1) The LightGBM model with calls from its calibrated probabilities instead of its own call: the class with the highest
    calibrated probability, and deteriorating from a calibrated probability of 0.5 on; against Agent A on the same windows.
(2) The second runs of both arms on the retest windows: B' - A', beside B - A of the first runs on the same windows.
(3) The number of windows in which nursing documentation or a clinical note existed by the end of the half hour.

Loaders, analysis sets and bootstrap are the frozen script's (results/official_analysis.py). Only aggregates are written.

    agent/.venv-wfdb/bin/python results/posthoc_v23_numbers.py    # -> results/output/posthoc_v23_numbers/
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "results"))
import official_analysis as OA  # noqa: E402

OUT = REPO / "results/output/posthoc_v23_numbers"
FOLDERS = {"qwen4": "official_v2_qwen4", "medgemma2": "official_v2_medgemma2"}
ABLATION = {"qwen4": "ablation_v1_qwen4", "medgemma2": "ablation_v1_medgemma2"}
KEEP = ("balanced_accuracy", "sensitivity", "specificity", "called_deteriorating")
res, lines = {"calibrated_calls": {}, "second_runs": {}, "nursing": {}}, []


def say(t=""):
    print(t)
    lines.append(t)


def txt(e, sign=False):
    f = "+.1f" if sign else ".1f"
    return f"{100 * e['value']:{f}} [{100 * e['ci_low']:{f}}, {100 * e['ci_high']:{f}}]"


oracle = OA.load_oracle_set(REPO / OA.DEFAULT_ORACLE, True, "Oracle set")
lgbm = OA.load_lgbm(REPO / OA.DEFAULT_LGBM)
mains = {k: OA.load_agent_folder(OA.OUTPUTS / f, "main", True) for k, f in FOLDERS.items()}
reps = {k: OA.load_agent_folder(OA.OUTPUTS / f"{f}_repeat", "repeat", True) for k, f in FOLDERS.items()}
kept = {k: OA.paired_set(OA.records(mains[k]), oracle, (mains[k], "A"), (mains[k], "B"), lgbm)[0] for k in FOLDERS}

# ---- (1) calls from the calibrated probabilities
table = pd.read_parquet(REPO / OA.DEFAULT_LGBM / "loso_predictions.parquet",
                        columns=["icustay_id", "end_min", "kind", "p_det", "p_stable", "p_imp", "call"])
table = table[table.kind == "window"]
P = {(int(r.icustay_id), int(r.end_min)): (r.p_imp, r.p_stable, r.p_det) for r in table.itertuples()}   # order of OA.CLASSES
assert OA.CLASSES == ("improving", "stable", "deteriorating")
assert all(abs(sum(v) - 1) < 1e-6 for v in P.values())
say("(1) LightGBM with calls from the calibrated probabilities")
for k in FOLDERS:
    win = sorted(kept[k])
    subj = np.array([oracle["subject"][s] for s, _ in win], dtype=int)
    ref = OA.codes([oracle["labels"][w] for w in win])
    boot = OA.Bootstrap(subj)
    readers = {
        "A": OA.codes([mains[k]["runs"][(*w, "A")]["label"] for w in win]),
        "B": OA.codes([mains[k]["runs"][(*w, "B")]["label"] for w in win]),
        "LightGBM, own call": OA.codes([lgbm["call"][w] for w in win]),
        "LightGBM, highest calibrated": np.array([int(np.argmax(P[w])) for w in win]),
        "LightGBM, calibrated P >= 0.5": np.array([OA.DET if P[w][2] >= 0.5 else 1 for w in win]),
    }
    r = OA.score(boot, subj, ref, readers, [(m, "A") for m in readers if m.startswith("LightGBM")])
    res["calibrated_calls"][k] = {"n_windows": r["n_windows"], "n_deteriorating": r["n_deteriorating"],
                                  "readers": {n: {m: v[m] for m in KEEP} for n, v in r["readers"].items()},
                                  "differences": {n: {m: v[m] for m in KEEP} for n, v in r["differences"].items()},
                                  "called_deteriorating_n": {n: int((v == OA.DET).sum()) for n, v in readers.items()}}
    say(f"\n{k}: {r['n_windows']} windows, {r['n_deteriorating']} deteriorating")
    for n, v in r["readers"].items():
        say(f"  {n:32s} BA {txt(v['balanced_accuracy'])}, recall {txt(v['sensitivity'])}, specificity {txt(v['specificity'])}, "
            f"called deteriorating {int((readers[n] == OA.DET).sum())}")
    for n, v in r["differences"].items():
        say(f"  {n:40s} BA {txt(v['balanced_accuracy'], True)}, recall {txt(v['sensitivity'], True)}, specificity {txt(v['specificity'], True)}")

# ---- (2) the second runs
say("\n(2) second runs on the retest windows")
for k in FOLDERS:
    ok = lambda f, w, a: (*w, a) in f["runs"] and f["runs"][(*w, a)]["answered"] and not f["runs"][(*w, a)]["violation"]
    win = [w for w in sorted(kept[k]) if ok(reps[k], w, "A") and ok(reps[k], w, "B")]
    subj = np.array([oracle["subject"][s] for s, _ in win], dtype=int)
    ref = OA.codes([oracle["labels"][w] for w in win])
    boot = OA.Bootstrap(subj)
    lab = lambda f, a: OA.codes([f["runs"][(*w, a)]["label"] for w in win])
    readers = {"A": lab(mains[k], "A"), "B": lab(mains[k], "B"), "A'": lab(reps[k], "A"), "B'": lab(reps[k], "B")}
    r = OA.score(boot, subj, ref, readers, [("A", "B"), ("A'", "B'"), ("A", "A'"), ("B", "B'")])
    res["second_runs"][k] = {"n_windows": r["n_windows"], "n_patients": r["n_patients"], "n_deteriorating": r["n_deteriorating"],
                             "readers": {n: {m: v[m] for m in KEEP} for n, v in r["readers"].items()},
                             "differences": {n: {m: v[m] for m in KEEP} for n, v in r["differences"].items()}}
    say(f"\n{k}: {r['n_windows']} windows of {r['n_patients']} patients, {r['n_deteriorating']} deteriorating")
    for n, v in r["readers"].items():
        say(f"  {n:3s} BA {txt(v['balanced_accuracy'])}, recall {txt(v['sensitivity'])}, specificity {txt(v['specificity'])}")
    for n, v in r["differences"].items():
        say(f"  {n:8s} BA {txt(v['balanced_accuracy'], True)}, recall {txt(v['sensitivity'], True)}, specificity {txt(v['specificity'], True)}")

# ---- (3) nursing documentation and clinical notes, from the tool's stored outputs. The tool prints the headings of the notes
# and of the bedside assessment in every window and, where the record holds nothing, a fixed sentence below them, so a heading
# counts only if entries follow it (corrected on 2026-12-17: the first count took every heading for an entry).
common = sorted(set(kept["qwen4"]) & set(kept["medgemma2"]))
HEAD = {"notes": "**Clinical notes**", "bedside": "**Bedside assessment**", "earlier": "**Earlier findings**"}
EMPTY = {"notes": "No notes in the record for this patient up to this moment.", "bedside": "Nothing recorded up to this moment."}
found, unseen = {}, []


def holds(text):
    """Per heading: True if it stands in the text and entries follow it."""
    out = []
    for name, head in HEAD.items():
        i = text.find(head)
        out.append(i >= 0 and not (name in EMPTY and text[i + len(head):].lstrip().startswith(EMPTY[name])))
    return tuple(out)


for s, t in common:
    texts = []
    for k in FOLDERS:
        for folder, arms in ((FOLDERS[k], "AB"), (ABLATION[k], "RE")):
            for a in arms:
                f = OA.OUTPUTS / folder / f"case_{s}_realistic_t{t}_status_none{'' if a == 'A' else '_arm' + a}.json"
                if f.exists():
                    texts += [str(e.get("output")) for e in json.loads(f.read_text())["tool_log"] if e.get("tool") == "NursingAssessmentAndNotes"]
    if texts:
        seen = {holds(x) for x in texts}
        assert len(seen) == 1, (len(seen), "the tool's entries differ between runs of one window")
        found[(s, t)] = dict(zip(HEAD, seen.pop()))
    else:
        unseen.append((s, t))
res["nursing"] = {"n_windows": len(common), "windows_in_which_some_run_called_the_tool": len(found),
                  **{h: sum(v[h] for v in found.values()) for h in HEAD},
                  "any_of_the_three": sum(any(v.values()) for v in found.values()),
                  "bedside_or_earlier": sum(v["bedside"] or v["earlier"] for v in found.values())}
say("\n(3) " + json.dumps(res["nursing"]))

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "result.json").write_text(json.dumps(res, indent=1))
(OUT / "summary.txt").write_text("\n".join(lines) + "\n")
