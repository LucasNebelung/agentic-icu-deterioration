"""Post hoc (2026-12-10), existing official runs only: did Agent B follow the model's call of deteriorating less often
where the reading showed another class as more probable?

Background (protocol row of 2026-12-10 in oracle/protocol/bsc_freeze_2026-12-08.md): the sentence on the call rule
that the methodology describes ("The call is the class it scores highest before calibration ...") is in none of the
official arm-B readings. So in the windows where the model called deteriorating while the probabilities shown made
another class more likely, nothing in the reading said why.

Among the windows in which the model called deteriorating, two groups by the reading alone (never by an agent's answer
or the reference):
  conflict    another class shown higher than deteriorating, on the two decimals the agent read
  consistent  the others (ties at two decimals counted here and reported)
Per group: share answered deteriorating by Agent A and Agent B and B - A; take-over (Agent B calls deteriorating where
Agent A did not) and withdrawal (Agent B does not where Agent A did); the share the reference calls deteriorating.
Between the groups: the difference of B - A and of the take-over share. Sensitivity: only windows whose shown
probability of deteriorating lies in the range where conflict windows occur. Patient bootstrap as in the official
analysis (2,000 resamples, percentile interval, seed 20261209). Descriptive, no test.

    python results/posthoc_call_rule.py      # -> results/output/posthoc_call_rule/summary.txt, result.json

Checks, each must hold or the script stops: windows, patients and deteriorating windows equal the official analysis
(results/output/official_analysis/analysis.json); the counts of chapter 4 for the model's calls of deteriorating are
reproduced; no official reading contains the call-rule sentence; the probabilities in the reading text are those of
the tool-log data.
"""
import glob
import json
import re
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "agent/src/raw/evaluable_outputs"
OFFICIAL = REPO / "results/output/official_analysis/analysis.json"
OUT = REPO / "results/output/posthoc_call_rule"
FOLDERS = {"qwen4": "official_v2_qwen4", "medgemma2": "official_v2_medgemma2"}
SEED, N_BOOT = 20261209, 2000
RULE = "The call is the class it scores highest"
# Chapter 4 (4.3), the model's calls of deteriorating: windows, called by A, called by B, taken over of not called, withdrawn
CHAPTER4 = {"qwen4": (223, 151, 170, 21, 72, 2), "medgemma2": (222, 160, 203, 48, 62, 5)}
PROBS = re.compile(r"deteriorating (\d\.\d\d) · stable (\d\.\d\d) · improving (\d\.\d\d)\.")
det = lambda x: x == "deteriorating"


def windows(folder):
    """One record per window with a valid answer in both arms (as posthoc_by_call.windows), plus what the reading showed."""
    runs = {}
    for f in glob.glob(str(ROOT / folder / "case_*.json")):
        d = json.loads(Path(f).read_text())
        m = d["metadata"]
        runs[((m["icustay_id"], m["prediction_time_minutes"]), m.get("arm") or "A")] = d
    out, with_rule = [], 0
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
        opening = next(x for x in b["conversation"]["icu_physician"] if x.get("role") == "user")["content"]
        with_rule += RULE in mod["output"] or RULE in opening
        shown = PROBS.search(mod["output"])
        assert shown and shown.group(0) in opening, f"{k}: probabilities not found in the reading and the opening"
        pd_, ps, pi = (float(x) for x in shown.groups())
        p = mod["data"]["p"]
        assert (round(p["det"], 2), round(p["stable"], 2), round(p["imp"], 2)) == (pd_, ps, pi) or \
            max(abs(p["det"] - pd_), abs(p["stable"] - ps), abs(p["imp"] - pi)) <= 0.005 + 1e-9, f"{k}: text != data"
        out.append(dict(patient=b["metadata"]["subject_id"], A=det(la), B=det(lb), M=det(mod["data"]["call"]),
                        O=det(b["status"]["oracle"]["patient_status"]["label"]), p_det=pd_,
                        conflict=det(mod["data"]["call"]) and max(ps, pi) > pd_,
                        tie=det(mod["data"]["call"]) and max(ps, pi) == pd_))
    return out, with_rule


def cols(w):
    """Per window: n, A det, B det, A not det, B det where A not, A det, B not where A det, reference det."""
    return np.array([1, w["A"], w["B"], not w["A"], w["B"] and not w["A"], w["A"], w["A"] and not w["B"], w["O"]], float)


def measures(s):
    n, a, b, a_not, take, a_det, withdraw, ref = s
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.array([a / n, b / n, (b - a) / n, take / a_not, withdraw / a_det, ref / n]) * 100


NAMES = ["Agent A called deteriorating", "Agent B called deteriorating", "B - A", "take-over (B where A not)",
         "withdrawal (B not where A did)", "reference deteriorating"]


def analyse(ws, groups):
    pats = sorted({w["patient"] for w in ws})
    idx = {p: i for i, p in enumerate(pats)}
    per = {g: np.zeros((len(pats), 8)) for g in groups}
    for w in ws:
        for g, keep in groups.items():
            if keep(w):
                per[g][idx[w["patient"]]] += cols(w)
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, len(pats), size=(N_BOOT, len(pats)))
    res = {}
    for g, m in per.items():
        point = measures(m.sum(0))
        boot = np.array([measures(m[d].sum(0)) for d in draws])
        lo, hi = np.nanpercentile(boot, [2.5, 97.5], axis=0)
        s = m.sum(0)
        res[g] = {"windows": int(s[0]), "A_det": int(s[1]), "B_det": int(s[2]), "A_not": int(s[3]), "taken_over": int(s[4]),
                  "A_det_n": int(s[5]), "withdrawn": int(s[6]), "reference_det": int(s[7]),
                  "measures": {n: [round(float(x), 1), round(float(l), 1), round(float(h), 1)]
                               for n, x, l, h in zip(NAMES, point, lo, hi)}, "_boot": boot, "_point": point}
    g1, g2 = list(groups)[:2]
    diff = {}
    for j, name in ((2, "B - A"), (3, "take-over (B where A not)")):
        d = res[g1]["_boot"][:, j] - res[g2]["_boot"][:, j]
        lo, hi = np.nanpercentile(d, [2.5, 97.5])
        diff[name] = [round(float(res[g1]["_point"][j] - res[g2]["_point"][j]), 1), round(float(lo), 1), round(float(hi), 1)]
    for g in res:
        del res[g]["_boot"], res[g]["_point"]
    return res, {f"{g1} minus {g2}": diff}


def main():
    official = json.loads(OFFICIAL.read_text())["models"]
    out, lines = {}, []
    for llm, folder in FOLDERS.items():
        ws, with_rule = windows(folder)
        aset = official[llm]["analysis_set"]
        assert len(ws) == aset["windows"] and len({w["patient"] for w in ws}) == aset["patients"], llm
        assert sum(w["O"] for w in ws) == aset["deteriorating"], llm
        assert with_rule == 0, f"{llm}: {with_rule} readings contain the call-rule sentence"
        called = [w for w in ws if w["M"]]
        n_a, n_b = sum(w["A"] for w in called), sum(w["B"] for w in called)
        take = sum(w["B"] and not w["A"] for w in called); a_not = sum(not w["A"] for w in called)
        withdrawn = sum(w["A"] and not w["B"] for w in called)
        assert (len(called), n_a, n_b, take, a_not, withdrawn) == CHAPTER4[llm], (llm, len(called), n_a, n_b, take, a_not, withdrawn)
        conflict = [w for w in called if w["conflict"]]
        lo_p, hi_p = min(w["p_det"] for w in conflict), max(w["p_det"] for w in conflict)
        groups = {"conflict": lambda w: w["M"] and w["conflict"], "consistent": lambda w: w["M"] and not w["conflict"]}
        main_res, main_diff = analyse(ws, groups)
        band = {"conflict": lambda w: w["M"] and w["conflict"],
                "consistent": lambda w: w["M"] and not w["conflict"] and lo_p <= w["p_det"] <= hi_p}
        band_res, band_diff = analyse(ws, band)
        out[llm] = {"analysed_windows": len(ws), "model_called_det": len(called), "conflict": len(conflict),
                    "ties_counted_consistent": sum(w["tie"] for w in called),
                    "shown_p_det_range_of_conflict": [lo_p, hi_p], "readings_with_call_rule_sentence": with_rule,
                    "groups": main_res, "difference": main_diff,
                    "sensitivity_same_p_range": {"groups": band_res, "difference": band_diff}}
        lines.append(f"\n=== {llm}: {len(ws)} analysed windows, model called deteriorating in {len(called)}; "
                     f"conflict {len(conflict)} (shown P(det) {lo_p:.2f}-{hi_p:.2f}), ties {out[llm]['ties_counted_consistent']}; "
                     f"readings with the call-rule sentence: {with_rule}")
        for title, res, diff in (("all calls of deteriorating", main_res, main_diff),
                                 (f"sensitivity: shown P(det) {lo_p:.2f}-{hi_p:.2f} only", band_res, band_diff)):
            lines.append(f"  -- {title}")
            for g, r in res.items():
                lines.append(f"     {g}: {r['windows']} windows ({r['reference_det']} deteriorating by the reference); "
                             f"A called {r['A_det']}, B {r['B_det']}; taken over {r['taken_over']} of {r['A_not']}, "
                             f"withdrawn {r['withdrawn']} of {r['A_det_n']}")
                for n, (x, l, h) in r["measures"].items():
                    lines.append(f"        {n:32s} {x:6.1f}  [{l:.1f}, {h:.1f}]")
            for k, d in diff.items():
                for n, (x, l, h) in d.items():
                    lines.append(f"     {k}, {n}: {x:+.1f} points [{l:+.1f}, {h:+.1f}]")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "result.json").write_text(json.dumps(out, indent=1))
    text = ("Post hoc: the model's calls of deteriorating, split by whether the reading showed another class as more "
            "probable (the call-rule sentence was in none of the readings). Percent, 95 % patient-bootstrap CI "
            f"({N_BOOT} resamples, seed {SEED}). Descriptive.\n" + "\n".join(lines) + "\n")
    (OUT / "summary.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
