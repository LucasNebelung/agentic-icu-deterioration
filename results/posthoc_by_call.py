"""Post hoc (2026-12-10), existing official runs only: each arm's agreement with the reference, split by the model's
call and by whether that call was right. Source of Figure 9 of the thesis (fig:by-call, drawn by
latex/figures_src/results_overview.py --by-call <by_call_numbers.json>).

The split conditions on the model's call and the reference only, never on Agent A's answer, so it carries no
regression to the mean between the arms. Patient bootstrap as in the official analysis (2,000 resamples, percentile
interval, seed 20261209). First computed as a draft in results/output/draft_fig09/by_call_numbers.py; this is the same
computation with the repository's paths, two checks, and the gross changes between the arms added per cell (how many
windows changed from Agent A to Agent B in each direction; the net counts hide them).

    python results/posthoc_by_call.py        # -> results/output/posthoc_by_call/by_call_numbers.json, summary.txt

Checks, each must hold or the script stops:
  1. windows, patients, deteriorating windows and the agreement of A, B and the model's call with the reference equal
     results/output/official_analysis/analysis.json (the frozen analysis of the unsealing);
  2. every number of the draft's by_call_numbers.json, if that file is still there, is reproduced exactly.
"""
import glob
import json
import os
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "agent/src/raw/evaluable_outputs"
OFFICIAL = REPO / "results/output/official_analysis/analysis.json"
DRAFT = REPO / "results/output/draft_fig09/by_call_numbers.json"
OUT = REPO / "results/output/posthoc_by_call"
FOLDERS = {"qwen4": "official_v2_qwen4", "medgemma2": "official_v2_medgemma2"}
det = lambda x: x == "deteriorating"


def windows(folder):
    runs = {}
    for f in glob.glob(os.path.join(ROOT, folder, "case_*.json")):
        d = json.load(open(f))
        m = d["metadata"]
        runs[((m["icustay_id"], m["prediction_time_minutes"]), m.get("arm") or "A")] = d
    out = []
    for k in sorted({k for k, _ in runs}):
        a, b = runs.get((k, "A")), runs.get((k, "B"))
        if not a or not b:
            continue
        try:
            la = a["status"]["student"]["patient_status"]["label"]
            lb = b["status"]["student"]["patient_status"]["label"]
        except Exception:
            continue
        if la is None or lb is None:
            continue
        mod = next(t for t in b["tool_log"] if t["tool"] == "DeteriorationModel")
        out.append(dict(patient=b["metadata"]["subject_id"], A=det(la), B=det(lb), M=det(mod["data"]["call"]),
                        O=det(b["status"]["oracle"]["patient_status"]["label"]), p=mod["data"]["p"]["det"]))
    return out


CELLS = [("all", lambda w: True), ("right_not", lambda w: not w["M"] and not w["O"]), ("right_det", lambda w: w["M"] and w["O"]),
         ("wrong_missed", lambda w: not w["M"] and w["O"]), ("wrong_false", lambda w: w["M"] and not w["O"]),
         ("right", lambda w: w["M"] == w["O"]), ("wrong", lambda w: w["M"] != w["O"]),
         ("call_not", lambda w: not w["M"]), ("call_det", lambda w: w["M"])]
NAMES = {"all": "all windows", "right": "model's call right", "right_not": "  it called not deteriorating",
         "right_det": "  it called deteriorating", "wrong": "model's call wrong", "wrong_missed": "  a deterioration it missed",
         "wrong_false": "  a false alarm", "call_not": "model called not deteriorating", "call_det": "model called deteriorating"}


def stats(ws):
    n = len(ws)
    a = sum(w["A"] == w["O"] for w in ws); b = sum(w["B"] == w["O"] for w in ws)
    return n, a, b, sum(w["A"] for w in ws), sum(w["B"] for w in ws)


def analyse(ws, n_boot=2000, seed=20261209):
    rng = np.random.default_rng(seed)
    pats = sorted({w["patient"] for w in ws})
    by = {p: [w for w in ws if w["patient"] == p] for p in pats}
    res = {}
    for key, cond in CELLS:
        sub = [w for w in ws if cond(w)]
        n, a, b, ad, bd = stats(sub)
        res[key] = dict(n=n, A=a / n, B=b / n, A_right=a, B_right=b, A_det=ad, B_det=bd, d=dict(value=(b - a) / n),
                        A_share_det=ad / n, B_share_det=bd / n, d_det=dict(value=(bd - ad) / n))
    boots = {key: [] for key, _ in CELLS}
    boots_det = {key: [] for key, _ in CELLS}
    per = {key: np.array([[sum(1 for w in by[p] if cond(w)), sum(w["A"] == w["O"] for w in by[p] if cond(w)),
                           sum(w["B"] == w["O"] for w in by[p] if cond(w)), sum(w["A"] for w in by[p] if cond(w)),
                           sum(w["B"] for w in by[p] if cond(w))] for p in pats]) for key, cond in CELLS}
    for _ in range(n_boot):
        draw = rng.integers(0, len(pats), len(pats))
        for key, _c in CELLS:
            s = per[key][draw].sum(axis=0)
            if s[0]:
                boots[key].append((s[2] - s[1]) / s[0])
                boots_det[key].append((s[4] - s[3]) / s[0])
    for key in boots:
        lo, hi = np.percentile(boots[key], [2.5, 97.5])
        res[key]["d"].update(ci_low=float(lo), ci_high=float(hi))
        lo, hi = np.percentile(boots_det[key], [2.5, 97.5])
        res[key]["d_det"].update(ci_low=float(lo), ci_high=float(hi))
    # gross changes between the arms (added 2026-12-10; counts only)
    for key, cond in CELLS:
        sub = [w for w in ws if cond(w)]
        res[key]["changes"] = dict(
            A_det_B_not=sum(w["A"] and not w["B"] for w in sub), A_not_B_det=sum(w["B"] and not w["A"] for w in sub),
            both_det=sum(w["A"] and w["B"] for w in sub), both_not=sum(not w["A"] and not w["B"] for w in sub),
            only_A_right=sum(w["A"] == w["O"] != w["B"] for w in sub), only_B_right=sum(w["B"] == w["O"] != w["A"] for w in sub))
    return res


def same(old, new, path=""):
    """Every number of the draft is in the new result, exactly."""
    if isinstance(old, dict):
        for k, v in old.items():
            assert k in new, f"missing {path}/{k}"
            same(v, new[k], f"{path}/{k}")
    else:
        assert old == new, f"{path}: draft {old!r}, now {new!r}"


if __name__ == "__main__":
    official = json.load(open(OFFICIAL))["models"]
    out, lines = {}, []

    def say(text=""):
        print(text)
        lines.append(text)

    say("Agreement with the reference by the model's call, post hoc 2026-12-10 (official runs, no new run)")
    say("B - A with the patient-bootstrap interval; changes = windows whose binary answer differs between the arms")
    for mod, folder in FOLDERS.items():
        ws = windows(folder)
        out[mod] = analyse(ws)
        off, r = official[mod], out[mod]
        assert len(ws) == off["analysis_set"]["windows"] and len({w["patient"] for w in ws}) == off["analysis_set"]["patients"]
        assert sum(w["O"] for w in ws) == off["analysis_set"]["deteriorating"]
        readers = off["arms"]["readers"]
        assert abs(r["all"]["A"] - readers["A"]["agreement_binary"]["value"]) < 1e-12
        assert abs(r["all"]["B"] - readers["B"]["agreement_binary"]["value"]) < 1e-12
        assert abs(r["right"]["n"] / len(ws) - readers["LightGBM"]["agreement_binary"]["value"]) < 1e-12
        say(f"\n== {mod}: {len(ws)} windows, {len({w['patient'] for w in ws})} patients (equal to the official analysis)")
        for key in ("all", "right", "right_not", "right_det", "wrong", "wrong_missed", "wrong_false", "call_not", "call_det"):
            c, ch = r[key], r[key]["changes"]
            say(f"  {NAMES[key]:32s} n={c['n']:4d}  agree A {100 * c['A']:5.1f} % ({c['A_right']:3d}) -> B {100 * c['B']:5.1f} % ({c['B_right']:3d})  "
                f"B-A {100 * c['d']['value']:+5.1f} [{100 * c['d']['ci_low']:+5.1f}, {100 * c['d']['ci_high']:+5.1f}]  | "
                f"called det A {c['A_det']:3d}, B {c['B_det']:3d}  | changes: A det -> B not {ch['A_det_B_not']:3d}, "
                f"A not -> B det {ch['A_not_B_det']:3d}; only A right {ch['only_A_right']:3d}, only B right {ch['only_B_right']:3d}")
    if DRAFT.exists():
        same(json.load(open(DRAFT)), out)
        say("\nEvery number of results/output/draft_fig09/by_call_numbers.json is reproduced exactly.")
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUT / "by_call_numbers.json", "w"), indent=1)
    (OUT / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
