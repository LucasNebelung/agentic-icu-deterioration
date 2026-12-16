"""POST HOC, exploratory (specified in the study protocol, row of 2026-12-16, before this ran): how the two agent LLMs
differed in their answers. Qwen4 and MedGemma 2 on the windows analysed for both, as Agent A and as Agent B.

Loaders, pairing, metrics and bootstrap are the frozen script's (results/official_analysis.py). Only aggregates are
written, no text of an answer. The script stops unless its balanced accuracies equal results/output/posthoc_llm_head_to_head.

    agent/.venv-wfdb/bin/python results/posthoc_llm_profile.py    # -> results/output/posthoc_llm_profile/
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "results"))
import official_analysis as OA  # noqa: E402
import cohort_severity as CS  # noqa: E402

OUT = REPO / "results/output/posthoc_llm_profile"
FOLDERS = {"qwen4": "official_v2_qwen4", "medgemma2": "official_v2_medgemma2"}
NAMES = {"qwen4": "Qwen4", "medgemma2": "MedGemma 2"}
CL, DOM, DET = OA.CLASSES, OA.DOMAINS, OA.DET
lines = []


def say(t=""):
    print(t)
    lines.append(t)


def pct(e):
    return "n/a" if e["value"] is None else f"{100 * e['value']:.1f} [{100 * e['ci_low']:.1f}, {100 * e['ci_high']:.1f}]"


def spct(e):
    return "n/a" if e["value"] is None else f"{100 * e['value']:+.1f} [{100 * e['ci_low']:+.1f}, {100 * e['ci_high']:+.1f}]"


oracle = OA.load_oracle_set(REPO / OA.DEFAULT_ORACLE, True, "Oracle set")
lgbm = OA.load_lgbm(REPO / OA.DEFAULT_LGBM)
mains = {k: OA.load_agent_folder(OA.OUTPUTS / f, "main", True) for k, f in FOLDERS.items()}
kept = {k: OA.paired_set(OA.records(mains[k]), oracle, (mains[k], "A"), (mains[k], "B"), lgbm)[0] for k in FOLDERS}
common = sorted(set(kept["qwen4"]) & set(kept["medgemma2"]))
subj = np.array([oracle["subject"][s] for s, _ in common], dtype=int)
boot = OA.Bootstrap(np.array([oracle["subject"][s] for s, _ in kept["qwen4"]], dtype=int))
ref = OA.codes([oracle["labels"][w] for w in common])
det = ref == DET
n = len(common)


def raw(folder, s, t, arm):
    d = json.loads((OA.OUTPUTS / folder / f"case_{s}_realistic_t{t}_status_none{'' if arm == 'A' else '_armB'}.json").read_text())
    st, orc = d["status"]["student"], d["status"]["oracle"]
    dom = lambda x: [((x.get("domain_status") or {}).get(k) or {}).get("label") for k in DOM]
    return dom(st), len(st.get("acute_problems") or []), dom(orc), len(orc.get("acute_problems") or []), [e.get("tool") for e in d["tool_log"]]


R = {k: {a: [raw(FOLDERS[k], s, t, a) for s, t in common] for a in "AB"} for k in FOLDERS}
code = {c: i for i, c in enumerate(CL)}
darr = lambda rows, j: np.array([[code.get(x, -1) for x in r[j]] for r in rows])
Dans = {k: {a: darr(R[k][a], 0) for a in "AB"} for k in FOLDERS}
Dref = darr(R["qwen4"]["A"], 2)
assert all((darr(R[k][a], 2) == Dref).all() for k in FOLDERS for a in "AB")
assert all(frozenset(DOM[j] for j in range(4) if Dref[i, j] == DET) == oracle["domains"][w] for i, w in enumerate(common))
ans = {k: {a: OA.codes([mains[k]["runs"][(s, t, a)]["label"] for s, t in common]) for a in "AB"} for k in FOLDERS}
h2h = json.load(open(REPO / "results/output/posthoc_llm_head_to_head/result.json"))
res = {"n_windows": n, "n_patients": len(set(subj)), "arms": {}}

say("POST HOC, exploratory: how Qwen4 and MedGemma 2 differed in their answers (protocol row of 2026-12-16)")
say(f"{n} windows of {len(set(subj))} patients analysed for both LLMs; reference: {int(det.sum())} deteriorating, "
    f"{int((ref == code['stable']).sum())} stable, {int((ref == code['improving']).sum())} improving")
say(f"patient bootstrap, {OA.N_BOOT} resamples, seed {OA.BOOTSTRAP_SEED}")


def pair(refb, q, g, mask=None, names=("balanced_accuracy", "sensitivity", "specificity", "called_deteriorating")):
    """Binary measures of both LLMs against refb and their paired difference, on the masked windows."""
    m = np.ones(n, bool) if mask is None else mask
    to = lambda x: np.where(x, DET, 0)
    pt, bs = boot.sums(subj[m], np.hstack([OA.bin_cols(to(refb[m]), to(q[m])), OA.bin_cols(to(refb[m]), to(g[m]))]))
    out = {}
    for name in names:
        vq, vg = OA.bin_metric(pt[0:4], name), OA.bin_metric(pt[4:8], name)
        bq, bg = OA.bin_metric(bs[:, 0:4], name), OA.bin_metric(bs[:, 4:8], name)
        out[name] = {"qwen4": OA.est(vq, bq), "medgemma2": OA.est(vg, bg), "diff": OA.est(vq - vg, bq - bg)}
    return out


for a in "AB":
    q, g = ans["qwen4"][a], ans["medgemma2"][a]
    r = res["arms"][a] = {}
    chk = pair(det, q == DET, g == DET)
    for k in FOLDERS:
        assert abs(chk["balanced_accuracy"][k]["value"] - h2h["arms"][a]["levels"]["balanced_accuracy"][k]["value"]) < 1e-9
    say(f"\n================ Agent {a} ================")

    say("(1) classes given, and the answers per class of the reference")
    for k in FOLDERS:
        x = ans[k][a]
        say(f"  {NAMES[k]:11s} gives " + ", ".join(f"{CL[c]} {int((x == c).sum())} ({100 * (x == c).mean():.1f} %)" for c in range(3)))
        M = OA.confusion(ref, x)
        r.setdefault("confusion", {})[k] = M
        for c in range(3):
            row = M[f"reference_{CL[c]}"]
            say(f"      reference {CL[c]:13s} n={sum(row.values()):3d}: " + ", ".join(f"{y[7:]} {v} ({100 * v / sum(row.values()):.1f} %)" for y, v in row.items()))

    say("(2) organ systems: the answer's own label against the Oracle's label of the same organ system (deteriorating vs not)")
    r["domains"] = {}
    for j, d in enumerate(DOM):
        ok = Dref[:, j] >= 0
        for k in FOLDERS:
            ok &= Dans[k][a][:, j] >= 0
        p = pair(Dref[:, j] == DET, Dans["qwen4"][a][:, j] == DET, Dans["medgemma2"][a][:, j] == DET, ok)
        r["domains"][d] = {"n": int(ok.sum()), "reference_deteriorating": int((Dref[ok, j] == DET).sum()), **p}
        say(f"  {d} (n={int(ok.sum())}, Oracle deteriorating {int((Dref[ok, j] == DET).sum())}, improving {int((Dref[ok, j] == 0).sum())})")
        for k in FOLDERS:
            x = Dans[k][a][ok, j]
            imp = {"given": int((x == 0).sum()), "right": int(((x == 0) & (Dref[ok, j] == 0)).sum())}
            r["domains"][d].setdefault("improving", {})[k] = imp
            say(f"    {NAMES[k]:11s} BA {pct(p['balanced_accuracy'][k])}, recall {pct(p['sensitivity'][k])}, specificity {pct(p['specificity'][k])}, "
                f"called det. {int((x == DET).sum())}, improving {imp['given']} ({imp['right']} as the Oracle)")
        say(f"    Qwen4 - MedGemma 2: BA {spct(p['balanced_accuracy']['diff'])}, recall {spct(p['sensitivity']['diff'])}, "
            f"specificity {spct(p['specificity']['diff'])}, called det. {spct(p['called_deteriorating']['diff'])}")

    say("(3) overall label 'deteriorating' by the number of organ systems the answer itself calls deteriorating")
    for k, (x, D) in {**{k: (ans[k][a], Dans[k][a]) for k in FOLDERS}, "oracle": (ref, Dref)}.items():
        nd = (D == DET).sum(1)
        tab = {int(c): [int(((x == DET) & (nd == c)).sum()), int((nd == c).sum())] for c in range(5)}
        r.setdefault("overall_by_n_domains", {})[k] = tab
        say(f"  {NAMES.get(k, 'Oracle'):11s} " + "; ".join(f"{c}: {v[0]}/{v[1]}" + (f" ({100 * v[0] / v[1]:.0f} %)" if v[1] else "") for c, v in tab.items())
            + f"; mean organ systems called deteriorating per window {nd.mean():.2f}")

    say("(4) calls of deteriorating against the reference")
    for k in FOLDERS:
        x, D = ans[k][a], Dans[k][a]
        f = (x == DET) & ~det
        miss = (x != DET) & det
        e = {"n": int(f.sum()), "reference_stable": int((f & (ref == 1)).sum()), "reference_improving": int((f & (ref == 0)).sum()),
             "organ_systems_called": {d: int((f & (D[:, j] == DET)).sum()) for j, d in enumerate(DOM)},
             "of_these_oracle_domain_not_deteriorating": {d: int((f & (D[:, j] == DET) & (Dref[:, j] != DET)).sum()) for j, d in enumerate(DOM)},
             "any_oracle_domain_deteriorating": int((f & (Dref == DET).any(1)).sum()),
             "missed": int(miss.sum()), "missed_called_stable": int((miss & (x == 1)).sum()), "missed_called_improving": int((miss & (x == 0)).sum()),
             "missed_with_own_domain_deteriorating": int((miss & (D == DET).any(1)).sum())}
        r.setdefault("false_calls", {})[k] = e
        say(f"  {NAMES[k]}: {json.dumps(e)}")

    say("(5) windows in which the two LLMs' binary answers differ")
    qd, gd = q == DET, g == DET
    diff = qd != gd
    say(f"  {int(diff.sum())} of {n} ({100 * diff.mean():.1f} %); Qwen4 as the reference in {int((diff & (qd == det)).sum())}, MedGemma 2 in {int((diff & (gd == det)).sum())}")
    for c in range(3):
        m = diff & (ref == c)
        say(f"    reference {CL[c]:13s} {int(m.sum()):3d}: Qwen4 right {int((m & (qd == det)).sum())}, MedGemma 2 right {int((m & (gd == det)).sum())}")
    both = (qd != det) & (gd != det)
    say(f"  both right {int(((qd == det) & (gd == det)).sum())}; both wrong {int(both.sum())}, of these both called deteriorating {int((both & ~det).sum())}, both missed {int((both & det).sum())}")
    r["differ"] = {"n": int(diff.sum()), "qwen4_right": int((diff & (qd == det)).sum()), "both_wrong": int(both.sum()),
                   "both_false_call": int((both & ~det).sum()), "both_missed": int((both & det).sum()),
                   "by_reference": {CL[c]: {"n": int((diff & (ref == c)).sum()), "qwen4_right": int((diff & (ref == c) & (qd == det)).sum())} for c in range(3)}}

    say("(6) acute problems listed per answer")
    for k in FOLDERS:
        x = np.array([z[1] for z in R[k][a]])
        r.setdefault("problems", {})[k] = {"mean": float(x.mean()), "median": float(np.median(x))}
        say(f"  {NAMES[k]:11s} mean {x.mean():.1f}, median {np.median(x):.0f}")
    x = np.array([z[3] for z in R["qwen4"]["A"]])
    say(f"  Oracle      mean {x.mean():.1f}, median {np.median(x):.0f}")
    r["problems"]["oracle"] = {"mean": float(x.mean()), "median": float(np.median(x))}

# how they worked, on the same windows (the counts over all 897 runs are in results/output/posthoc_tool_use)
say("\n(0) runs with a planning call, reading calls per run (median), and runs that called a tool, on the same windows")
res["work"] = {}
for a in "AB":
    for k in FOLDERS:
        T = [z[4] for z in R[k][a]]
        w = {"plan": sum("Plan" in x for x in T) / n, "median_reading_calls": float(np.median([len(mains[k]["runs"][(*c, a)]["reading_calls"]) for c in common])),
             **{x: sum(x in y for y in T) / n for x in ("CurrentTherapy", "Imaging", "Procedures")}}
        res["work"][f"{k}_{a}"] = w
        say(f"  Agent {a}, {NAMES[k]}: " + ", ".join(f"{x} {v:.0f}" if x.startswith("median") else f"{x} {100 * v:.1f} %" for x, v in w.items()))

# (5) continued: two runs of the same LLM, on the retest windows
say("\n(5, continued) share of windows in which two runs of the same arm differ (binary), retest windows; and the two LLMs on the same windows")
res["repeat"] = {}
reps = {k: OA.load_agent_folder(OA.OUTPUTS / f"{f}_repeat", "repeat", True) for k, f in FOLDERS.items()}
pos = {w: i for i, w in enumerate(common)}
for a in "AB":
    W = {k: [w for w in common if (*w, a) in reps[k]["runs"] and reps[k]["runs"][(*w, a)]["answered"]] for k in FOLDERS}
    for k in FOLDERS:
        d = sum((reps[k]["runs"][(*w, a)]["label"] == "deteriorating") != (ans[k][a][pos[w]] == DET) for w in W[k])
        res["repeat"][f"{k}_{a}"] = [d, len(W[k])]
        say(f"  Agent {a}, {NAMES[k]}: {d} of {len(W[k])}")
    w = sorted(set(W["qwen4"]) & set(W["medgemma2"]))
    d = sum((ans["qwen4"][a][pos[x]] == DET) != (ans["medgemma2"][a][pos[x]] == DET) for x in w)
    res["repeat"][f"two_llms_{a}"] = [d, len(w)]
    say(f"  Agent {a}, Qwen4 against MedGemma 2 (first runs): {d} of {len(w)}")

# (7) patient state at the window end
say("\n(7) by patient state at the window end: balanced accuracy of both LLMs")
S = CS.severity(pd.DataFrame([{"icustay_id": s, "end_min": t} for s, t in common]))
S = S.set_index(["icustay_id", "end_min"]).loc[common]
res["state"] = {}
for name, m in {"ventilated": S.vent.to_numpy(), "not ventilated": ~S.vent.to_numpy(), "vasopressor": S.vaso.to_numpy(),
                "no vasopressor": ~S.vaso.to_numpy(),
                "neither": ~(S.vent.to_numpy().astype(bool) | S.vaso.to_numpy().astype(bool))}.items():
    m = m.astype(bool)
    say(f"  {name}: {int(m.sum())} windows, {int((m & det).sum())} deteriorating")
    if (m & det).sum() < OA.MIN_STRATUM_WINDOWS:
        continue
    for a in "AB":
        p = pair(det, ans["qwen4"][a] == DET, ans["medgemma2"][a] == DET, m)
        res["state"][f"{name} {a}"] = p
        for nm, short in (("balanced_accuracy", "BA"), ("sensitivity", "recall"), ("specificity", "specificity")):
            say(f"    Agent {a} {short:11s} Qwen4 {pct(p[nm]['qwen4'])}, MedGemma 2 {pct(p[nm]['medgemma2'])}, difference {spct(p[nm]['diff'])}")

# added after the first run of this script had shown the strata: does the lead of Qwen4 itself differ between the strata,
# and how often was the tool that shows the running infusions read in them
say("\n(7, added after the first run) the lead of Qwen4 in balanced accuracy: inside minus outside the stratum, the same resamples")
bd = lambda x: np.where(x, DET, 0)
for name, m in {"ventilated": S.vent.to_numpy().astype(bool), "vasopressor": S.vaso.to_numpy().astype(bool),
                "ventilated or vasopressor": (S.vent | S.vaso).to_numpy().astype(bool)}.items():
    say(f"  {name}: {int(m.sum())} windows, {int((m & det).sum())} deteriorating")
    for a in "AB":
        X = [OA.bin_cols(bd(det), bd(ans[k][a] == DET)) * w[:, None] for w in (m, ~m) for k in FOLDERS]
        pt, bs = boot.sums(subj, np.hstack(X))
        f = lambda z: [OA.bin_metric(z[..., 4 * i:4 * i + 4], "balanced_accuracy") for i in range(4)]
        P, B = f(pt), f(bs)
        inter = OA.est((P[0] - P[1]) - (P[2] - P[3]), (B[0] - B[1]) - (B[2] - B[3]))
        res["state"][f"{name}, interaction {a}"] = inter
        say(f"    Agent {a}: inside {100 * (P[0] - P[1]):+.1f}, outside {100 * (P[2] - P[3]):+.1f}, difference {spct(inter)}")
        for k in FOLDERS:
            read = np.array(["CurrentTherapy" in mains[k]["runs"][(*w, a)]["reading_calls"] for w in common])
            say(f"      {NAMES[k]} read the current therapy in {int(read[m].sum())} of {int(m.sum())} inside, {int(read[~m].sum())} of {int((~m).sum())} outside")

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
json.dump(res, open(OUT / "result.json", "w"), indent=1, default=int)
