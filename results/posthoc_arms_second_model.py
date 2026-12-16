"""POST HOC, exploratory (requested in a review, fixed in the study protocol before the computation): the existing
answers of Agent A and Agent B (and the LightGBM's call) scored against the labels of a second hindsight labeller
(Gemini 4 Hydrogen) and against the original Oracle (Gemini 3.8 Flash), on the 300 windows of the first 100 test patients.
No new runs, no new labels. Loaders, pairing, metrics and bootstrap are the frozen script's (official_analysis.py).

The script stops unless the values against the Oracle reproduce results/output/official_analysis_first100_subset/analysis.json.

    python3 results/posthoc_arms_second_model.py      # -> results/output/posthoc_arms_second_model/summary.txt, result.json

2026-12-14 (protocol row of that day): the folders are arguments; the defaults are the 300-window run above. On all
test patients the check reference is the official analysis of the whole test set:
    python3 results/posthoc_arms_second_model.py --hydrogen oracle/runs/second_model_hydrogen_test_all299 \
        --oracle-set oracle/runs/official_v2_test_agent --official results/output/official_analysis \
        --lgbm-summary results/output/posthoc_lgbm_second_model_299/summary.txt --out results/output/posthoc_arms_second_model_299
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "results"))
import official_analysis as OA  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--hydrogen", default="oracle/runs/second_model_hydrogen_test_first100_all")
ap.add_argument("--oracle-set", default="oracle/runs/official_v2_test_agent_first100")
ap.add_argument("--official", default="results/output/official_analysis_first100_subset")
ap.add_argument("--lgbm-summary", default="results/output/posthoc_lgbm_second_model/summary.txt")
ap.add_argument("--out", default="results/output/posthoc_arms_second_model")
ARGS = ap.parse_args()
OUT = REPO / ARGS.out
FOLDERS = {"qwen4": "official_v2_qwen4", "medgemma2": "official_v2_medgemma2"}
NAMES = {"qwen4": "Qwen4", "medgemma2": "MedGemma 2"}
READERS = ("A", "B", "LightGBM")
REFS = ("Oracle", "Hydrogen")
MEASURES = {"balanced_accuracy": "balanced accuracy", "sensitivity": "recall", "specificity": "specificity",
            "precision": "precision", "agreement_binary": "binary agreement", "kappa_binary": "binary kappa"}
LAB_DIFF = {"balanced_accuracy": "balanced accuracy", "sensitivity": "recall", "specificity": "specificity",
            "agreement_binary": "binary agreement"}
lines = []


def say(text=""):
    print(text)
    lines.append(text)


def f3(e):
    return "n/a" if e["value"] is None else f"{e['value']:.3f} [{e['ci_low']:.3f}, {e['ci_high']:.3f}]"


def pts(e):
    return "n/a" if e["value"] is None else f"{100 * e['value']:+.1f} [{100 * e['ci_low']:+.1f}, {100 * e['ci_high']:+.1f}]"


def fail(msg):
    raise SystemExit("CHECK FAILED: " + msg)


orc = OA.load_oracle_set(REPO / ARGS.oracle_set, True, "oracle")
hyd = OA.load_oracle_set(REPO / ARGS.hydrogen, True, "second model")
lgbm = OA.load_lgbm(REPO / OA.DEFAULT_LGBM)
official = json.load(open(REPO / ARGS.official / "analysis.json"))["models"]
SCOPE = "the first 100 test patients" if orc["patients"] == 100 else f"all {orc['patients']} test patients"
CHECK_REF = Path(ARGS.official).name
mains = {k: OA.load_agent_folder(OA.OUTPUTS / f, "main", True) for k, f in FOLDERS.items()}

say("POST HOC, exploratory: Agent A, Agent B and the LightGBM's call scored against two hindsight labellers,")
say(f"the Oracle (Gemini 3.8 Flash) and Gemini 4 Hydrogen, on {SCOPE}. No significance tests, no multiplicity correction.")
say(f"patient bootstrap, {OA.N_BOOT} resamples, seed {OA.BOOTSTRAP_SEED}, percentile 95 % interval; one Bootstrap object per LLM,")
say("both labellers' sums and every difference on the same resamples. Binary: deteriorating vs not.")
say(f"Oracle set: {orc['path'].split('/')[-1]} ({len(orc['windows'])} windows); Hydrogen set: {hyd['path'].split('/')[-1]} ({len(hyd['windows'])} windows)")
say()

result = {"n_boot": OA.N_BOOT, "seed": OA.BOOTSTRAP_SEED, "llms": {}}
for k in FOLDERS:
    main = mains[k]
    kept_o = OA.paired_set(OA.records(main), orc, (main, "A"), (main, "B"), lgbm)[0]
    kept = [w for w in kept_o if hyd["labels"].get(w) in OA.CLASSES]
    removed = len(kept_o) - len(kept)
    subj, ref_o, (a, b) = OA.window_arrays(kept, orc, (main, "A"), (main, "B"))
    ref_h = OA.codes([hyd["labels"][w] for w in kept])
    hs = np.array([hyd["subject"][s] for s, _ in kept], dtype=int)
    if not (hs == subj).all():
        fail(f"{k}: the two label sets disagree on the patient of a stay")
    call = OA.codes([lgbm["call"][w] for w in kept])
    refs = {"Oracle": ref_o, "Hydrogen": ref_h}
    readers = {"A": a, "B": b, "LightGBM": call}
    boot = OA.Bootstrap(subj)
    n_pat = len(set(subj))

    # one sums call: columns 4*g .. 4*g+4, g = ref index * 3 + reader index
    X = np.hstack([OA.bin_cols(refs[r], readers[n]) for r in REFS for n in READERS])
    point, bs = boot.sums(subj, X)

    def part(S, r, n):
        g = REFS.index(r) * 3 + READERS.index(n)
        return S[..., 4 * g:4 * g + 4]

    def reader_est(r, n, m):
        return OA.est(OA.bin_metric(part(point, r, n), m), OA.bin_metric(part(bs, r, n), m))

    def diff_est(r, x, y, m):          # x - y
        return OA.est(OA.bin_metric(part(point, r, x), m) - OA.bin_metric(part(point, r, y), m),
                      OA.bin_metric(part(bs, r, x), m) - OA.bin_metric(part(bs, r, y), m))

    res = {"windows": len(kept), "patients": n_pat, "windows_before_hydrogen_restriction": len(kept_o),
           "removed_by_hydrogen_restriction": removed,
           "deteriorating": {r: int((refs[r] == OA.DET).sum()) for r in REFS},
           "readers": {r: {n: {m: reader_est(r, n, m) for m in MEASURES} for n in READERS} for r in REFS},
           "differences": {r: {"B - A": {m: diff_est(r, "B", "A", m) for m in MEASURES},
                               "B - LightGBM": {m: diff_est(r, "B", "LightGBM", m) for m in MEASURES}} for r in REFS}}
    lab = {}
    for m in LAB_DIFF:
        d_pt = (OA.bin_metric(part(point, "Hydrogen", "B"), m) - OA.bin_metric(part(point, "Hydrogen", "A"), m)) - \
               (OA.bin_metric(part(point, "Oracle", "B"), m) - OA.bin_metric(part(point, "Oracle", "A"), m))
        d_bs = (OA.bin_metric(part(bs, "Hydrogen", "B"), m) - OA.bin_metric(part(bs, "Hydrogen", "A"), m)) - \
               (OA.bin_metric(part(bs, "Oracle", "B"), m) - OA.bin_metric(part(bs, "Oracle", "A"), m))
        lab[f"(B - A) Hydrogen - (B - A) Oracle, {m}"] = OA.est(d_pt, d_bs)
    for n in ("A", "B"):
        m = "balanced_accuracy"
        lab[f"{n} against Hydrogen - {n} against the Oracle, {m}"] = OA.est(
            OA.bin_metric(part(point, "Hydrogen", n), m) - OA.bin_metric(part(point, "Oracle", n), m),
            OA.bin_metric(part(bs, "Hydrogen", n), m) - OA.bin_metric(part(bs, "Oracle", n), m))
    res["labeller_differences"] = lab

    # cross-tab of the two labellers; how many windows each reader called deteriorating per cell
    yo, yh = ref_o == OA.DET, ref_h == OA.DET
    cells = {"both deteriorating": yo & yh, "only the Oracle": yo & ~yh, "only Hydrogen": ~yo & yh, "neither": ~yo & ~yh}
    res["crosstab"] = {c: {"windows": int(m.sum()), **{f"{n} called deteriorating": int((readers[n][m] == OA.DET).sum())
                                                     for n in READERS}} for c, m in cells.items()}

    # ---- check 1: against the Oracle, the official first-100 analysis is reproduced -------------------------------
    off = official[k]
    if len(kept) != off["analysis_set"]["windows"]:
        fail(f"{k}: {len(kept)} windows, official analysis_set {off['analysis_set']['windows']}")
    if n_pat != off["analysis_set"]["patients"] or res["deteriorating"]["Oracle"] != off["analysis_set"]["deteriorating"]:
        fail(f"{k}: patients/deteriorating windows differ from the official analysis_set")
    check = ("balanced_accuracy", "sensitivity", "specificity", "agreement_binary", "precision", "kappa_binary")
    n_cmp = 0
    for n in READERS:
        for m in check:
            for q in ("value", "ci_low", "ci_high"):
                mine, ref = res["readers"]["Oracle"][n][m][q], off["arms"]["readers"][n][m][q]
                if abs(mine - ref) > 1e-9:
                    fail(f"{k} {n} {m} {q}: {mine} vs official {ref}")
                n_cmp += 1
    for name, key in (("B - A", "B - A"), ("B - LightGBM", "B - LightGBM")):
        for m in check:
            for q in ("value", "ci_low", "ci_high"):
                mine, ref = res["differences"]["Oracle"][name][m][q], off["arms"]["differences"][key][m][q]
                if abs(mine - ref) > 1e-9:
                    fail(f"{k} {name} {m} {q}: {mine} vs official {ref}")
                n_cmp += 1
    res["check1"] = (f"passed: {n_cmp} values (value, ci_low, ci_high) reproduce the official first-100 analysis to 1e-9"
                     if CHECK_REF == "official_analysis_first100_subset" else
                     f"passed: {n_cmp} values (value, ci_low, ci_high) reproduce {CHECK_REF} to 1e-9")
    result["llms"][k] = res

    # ---- summary ---------------------------------------------------------------------------------------------------
    say("=" * 120)
    say(f"{NAMES[k]}: {len(kept)} windows, {n_pat} patients; windows before the Hydrogen restriction {len(kept_o)}, removed by it {removed}")
    say(f"deteriorating windows: Oracle {res['deteriorating']['Oracle']}, Hydrogen {res['deteriorating']['Hydrogen']}")
    say(f"check 1 (against the Oracle = {'official first-100 analysis' if CHECK_REF == 'official_analysis_first100_subset' else CHECK_REF}, {NAMES[k]}): {res['check1']}")
    say("=" * 120)
    for r in REFS:
        say(f"-- against {r} --")
        say(f"{'':14s}" + "".join(f"{lbl:>26s}" for lbl in MEASURES.values()))
        for n in READERS:
            say(f"{n if n != 'LightGBM' else 'LightGBM call':14s}" + "".join(f"{f3(res['readers'][r][n][m]):>26s}" for m in MEASURES))
        for dn in ("B - A", "B - LightGBM"):
            say(f"{dn:14s}" + "".join(f"{pts(res['differences'][r][dn][m]):>26s}" for m in MEASURES) + "   (percentage points)")
        say()
    say("-- the difference between the labellers (Hydrogen minus Oracle), same resamples, percentage points --")
    for key, e in lab.items():
        say(f"  {key:70s}{pts(e):>26s}")
    say()
    say("-- windows by the two labellers, and how many each reader called deteriorating --")
    say(f"  {'':22s}{'windows':>9s}{'A':>8s}{'B':>8s}{'LightGBM':>10s}")
    for c, v in res["crosstab"].items():
        say(f"  {c:22s}{v['windows']:>9d}{v['A called deteriorating']:>8d}{v['B called deteriorating']:>8d}{v['LightGBM called deteriorating']:>10d}")
    say()

# ---- check 2: the LightGBM alone on all windows, against the earlier script's summary (printed, not asserted) -------
kept_all = sorted(w for w in orc["windows"] if orc["labels"].get(w) in OA.CLASSES and hyd["labels"].get(w) in OA.CLASSES and w in lgbm["p"])
s_all = np.array([orc["subject"][s] for s, _ in kept_all], dtype=int)
c_all = OA.codes([lgbm["call"][w] for w in kept_all])
boot_all = OA.Bootstrap(s_all)
say("=" * 120)
say(f"LightGBM call alone on all {len(kept_all)} windows with both labels and a reading ({len(set(s_all))} patients)")
prior = (REPO / ARGS.lgbm_summary).read_text()
prior_bacc = {m.group(1): float(m.group(2)) for m in re.finditer(r"^(Oracle|Hydrogen)\s*:.*?call: balanced accuracy ([0-9.]+)", prior, re.M)}
result["check2"] = {}
for r, lab_set in (("Oracle", orc), ("Hydrogen", hyd)):
    ref = OA.codes([lab_set["labels"][w] for w in kept_all])
    s = OA.score(boot_all, s_all, ref, {"LightGBM": c_all})["readers"]["LightGBM"]
    match = r in prior_bacc and f"{s['balanced_accuracy']['value']:.3f}" == f"{prior_bacc[r]:.3f}"
    say(f"  against {r:9s}: balanced accuracy {f3(s['balanced_accuracy'])}, recall {f3(s['sensitivity'])}, specificity {f3(s['specificity'])}, "
        f"agreement {f3(s['agreement_binary'])}, kappa {f3(s['kappa_binary'])}")
    say(f"    earlier summary (posthoc_lgbm_second_model): balanced accuracy {prior_bacc.get(r)}; matches to 3 decimals: {match}")
    result["check2"][r] = {"balanced_accuracy": s["balanced_accuracy"], "earlier_summary": prior_bacc.get(r), "match_3_decimals": bool(match)}
say()
say("The intervals cover the sampling of patients only. One run per window and arm; windows of one patient are resampled together.")
say("Qwen4 and MedGemma 2 are separate analyses on their own paired sets; no comparison between them is made here.")

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
json.dump(result, open(OUT / "result.json", "w"), indent=1)
