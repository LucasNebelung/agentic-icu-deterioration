"""POST HOC, exploratory (specified in the study protocol before this ran): the two agent LLMs head to head in the SAME
arm, paired by window: Qwen4 minus MedGemma 2 in balanced accuracy, recall, specificity, precision, binary agreement with
the reference and the share of windows called deteriorating; the agreement of the two LLMs' binary answers with each
other; for Agent B the share of answers equal to the model's call.

Windows: the intersection of the two LLMs' official analysis sets. Reference: the official Oracle set. Loaders, pairing,
metrics and bootstrap are the frozen script's (results/official_analysis.py); the same patient resamples serve both LLMs.
The script stops unless (1) it reproduces each LLM's official A and B (value and interval of balanced accuracy,
sensitivity, specificity, binary agreement) on that LLM's own analysis set and (2) both sets hold the same patients.

    agent/.venv-wfdb/bin/python results/posthoc_llm_head_to_head.py   # -> results/output/posthoc_llm_head_to_head/
"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "results"))
import official_analysis as OA  # noqa: E402

OUT = REPO / "results/output/posthoc_llm_head_to_head"
FOLDERS = {"qwen4": "official_v2_qwen4", "medgemma2": "official_v2_medgemma2"}
NAMES = {"qwen4": "Qwen4", "medgemma2": "MedGemma 2"}
MEASURES = {"balanced_accuracy": "balanced accuracy", "sensitivity": "recall (sensitivity)", "specificity": "specificity",
            "precision": "precision", "agreement_binary": "binary agreement", "called_deteriorating": "called deteriorating"}
CHECKED = ("balanced_accuracy", "sensitivity", "specificity", "agreement_binary")
DIFF = "difference of Qwen4 minus MedGemma 2 in the paired windows"
lines = []


def say(text=""):
    print(text)
    lines.append(text)


def fail(msg):
    raise SystemExit(f"CHECK FAILED: {msg}")


def pct(e):
    return f"{100 * e['value']:.1f} [{100 * e['ci_low']:.1f}, {100 * e['ci_high']:.1f}]"


def spct(e):
    return f"{100 * e['value']:+.1f} [{100 * e['ci_low']:+.1f}, {100 * e['ci_high']:+.1f}]"


def num(e):
    return f"{e['value']:.3f} [{e['ci_low']:.3f}, {e['ci_high']:.3f}]"


oracle = OA.load_oracle_set(REPO / OA.DEFAULT_ORACLE, True, "Oracle set")
lgbm = OA.load_lgbm(REPO / OA.DEFAULT_LGBM)
official = json.load(open(REPO / "results/output/official_analysis/analysis.json"))["models"]
mains = {k: OA.load_agent_folder(OA.OUTPUTS / f, "main", True) for k, f in FOLDERS.items()}
kept = {k: OA.paired_set(OA.records(mains[k]), oracle, (mains[k], "A"), (mains[k], "B"), lgbm)[0] for k in FOLDERS}
patients = {k: {oracle["subject"][s] for s, _ in kept[k]} for k in FOLDERS}

# ---- check 2: the same patients -----------------------------------------------------------------------------------
if patients["qwen4"] != patients["medgemma2"]:
    fail("the two analysis sets do not hold the same patients")
common = sorted(set(kept["qwen4"]) & set(kept["medgemma2"]))
patients_common = {oracle["subject"][s] for s, _ in common}

# ---- check 1: each LLM's official A and B on its own set ---------------------------------------------------------------
for k in FOLDERS:
    if len(kept[k]) != official[k]["analysis_set"]["windows"]:
        fail(f"{NAMES[k]}: {len(kept[k])} windows, official {official[k]['analysis_set']['windows']}")
    subj_k, ref_k, (a_k, b_k) = OA.window_arrays(kept[k], oracle, (mains[k], "A"), (mains[k], "B"))
    own = OA.score(OA.Bootstrap(subj_k), subj_k, ref_k, {"A": a_k, "B": b_k})
    for arm in "AB":
        for m in CHECKED:
            for part in ("value", "ci_low", "ci_high"):
                got, off = own["readers"][arm][m][part], official[k]["arms"]["readers"][arm][m][part]
                if got is None or off is None or abs(got - off) >= 1e-9:
                    fail(f"{NAMES[k]} arm {arm} {m} {part}: script {got}, analysis.json {off}")

# ---- the paired analysis on the common windows ---------------------------------------------------------------------
subj = np.array([oracle["subject"][s] for s, _ in common], dtype=int)
ref = OA.codes([oracle["labels"][w] for w in common])
boot = OA.Bootstrap(np.array([oracle["subject"][s] for s, _ in kept["qwen4"]], dtype=int))   # the same resamples as the own sets
DET = OA.DET
det_ref = ref == DET
ans = {k: {arm: OA.codes([mains[k]["runs"][(s, t, arm)]["label"] for s, t in common]) for arm in "AB"} for k in FOLDERS}

say("POST HOC, exploratory: Qwen4 and MedGemma 2 head to head in the same arm, paired by window")
say("(the difference of the two B - A effects is in results/output/posthoc_llm_difference/summary.txt and not recomputed here)")
say(f"patient bootstrap, {OA.N_BOOT} resamples, seed {OA.BOOTSTRAP_SEED}, percentile interval; the same patients drawn for both LLMs")
say(f"windows: Qwen4 {len(kept['qwen4'])}, MedGemma 2 {len(kept['medgemma2'])}, analysed for both {len(common)}; "
    f"patients {len(patients['qwen4'])} in each set, {len(patients_common)} in the common windows")
say("check 1: each LLM's official A and B (value and interval of balanced accuracy, recall, specificity, binary agreement) "
    "reproduced on its own set to 1e-9: passed")
say("check 2: both analysis sets hold the same patients: passed")
say(f"reference: {OA.DEFAULT_ORACLE}; deteriorating windows in the reference: {int(det_ref.sum())} of {len(ref)}")
say()

result = {"n_windows": {k: len(v) for k, v in kept.items()}, "n_common": len(common), "n_patients": len(patients["qwen4"]),
          "n_patients_common": len(patients_common), "n_deteriorating_reference": int(det_ref.sum()),
          "n_boot": OA.N_BOOT, "seed": OA.BOOTSTRAP_SEED, "oracle": OA.DEFAULT_ORACLE, "arms": {}}

for arm in "AB":
    q, g = ans["qwen4"][arm], ans["medgemma2"][arm]
    qd, gd = q == DET, g == DET
    point, bs = boot.sums(subj, np.hstack([OA.bin_cols(ref, q), OA.bin_cols(ref, g)]))
    res = {"levels": {}, "difference_qwen4_minus_medgemma2": {}}
    for m in MEASURES:
        vq, vg = OA.bin_metric(point[0:4], m), OA.bin_metric(point[4:8], m)
        bq, bg = OA.bin_metric(bs[:, 0:4], m), OA.bin_metric(bs[:, 4:8], m)
        res["levels"][m] = {"qwen4": OA.est(vq, bq), "medgemma2": OA.est(vg, bg)}
        res["difference_qwen4_minus_medgemma2"][m] = OA.est(vq - vg, bq - bg)
    say(f"== Agent {arm}: {DIFF}; {len(common)} windows (percentage points, 95 % interval)")
    say(f"{'':24s}{'Qwen4':>22s}{'MedGemma 2':>22s}{'Qwen4 - MedGemma 2':>26s}")
    for m, label in MEASURES.items():
        lv = res["levels"][m]
        say(f"{label:24s}{pct(lv['qwen4']):>22s}{pct(lv['medgemma2']):>22s}"
            f"{spct(res['difference_qwen4_minus_medgemma2'][m]):>26s}")
    say()

    # agreement of the two LLMs' binary answers with each other
    con = OA.concordance(boot, subj, q, g)
    only_q, only_g = qd & ~gd, gd & ~qd
    differ = only_q | only_g
    right_q, right_g = qd == det_ref, gd == det_ref          # binary answer equals the reference
    inter = {"agreement_binary": con["agreement_binary"], "kappa_binary": con["kappa_binary"],
             "binary_answers_differ": con["binary_answers_differ"],
             "qwen4_deteriorating_medgemma2_not": int(only_q.sum()), "medgemma2_deteriorating_qwen4_not": int(only_g.sum()),
             "where_they_differ": {
                 "n": int(differ.sum()),
                 "qwen4_agrees_with_reference": int((differ & right_q).sum()),
                 "medgemma2_agrees_with_reference": int((differ & right_g).sum()),
                 "qwen4_det_medgemma2_not__qwen4_right": int((only_q & right_q).sum()),
                 "qwen4_det_medgemma2_not__medgemma2_right": int((only_q & right_g).sum()),
                 "medgemma2_det_qwen4_not__qwen4_right": int((only_g & right_q).sum()),
                 "medgemma2_det_qwen4_not__medgemma2_right": int((only_g & right_g).sum())}}
    res["inter_llm"] = inter
    w = inter["where_they_differ"]
    say(f"Agent {arm}: the two LLMs' binary answers with each other")
    say(f"  same binary answer: {pct(inter['agreement_binary'])} % of {len(common)} windows; "
        f"Cohen's kappa {num(inter['kappa_binary'])}")
    say(f"  windows where they differ: {w['n']}")
    say(f"    Qwen4 deteriorating, MedGemma 2 not: {inter['qwen4_deteriorating_medgemma2_not']} "
        f"(Qwen4 agrees with the reference in {w['qwen4_det_medgemma2_not__qwen4_right']}, "
        f"MedGemma 2 in {w['qwen4_det_medgemma2_not__medgemma2_right']})")
    say(f"    MedGemma 2 deteriorating, Qwen4 not: {inter['medgemma2_deteriorating_qwen4_not']} "
        f"(Qwen4 agrees with the reference in {w['medgemma2_det_qwen4_not__qwen4_right']}, "
        f"MedGemma 2 in {w['medgemma2_det_qwen4_not__medgemma2_right']})")
    say(f"    in all differing windows: Qwen4 agrees with the reference in {w['qwen4_agrees_with_reference']}, "
        f"MedGemma 2 in {w['medgemma2_agrees_with_reference']}")
    say()

    if arm == "B":
        # the model's call per window: identical in both folders and the run's logged reading equals the model's table
        logged = {k: [mains[k]["runs"][(s, t, "B")]["logged_call"] for s, t in common] for k in FOLDERS}
        table = [lgbm["call"][w_] for w_ in common]
        same_folders = logged["qwen4"] == logged["medgemma2"]
        n_diff_table = {k: sum(x != y for x, y in zip(logged[k], table)) for k in FOLDERS}
        say(f"Agent B: the model's call per window is the same in both folders: {same_folders} "
            f"({sum(x != y for x, y in zip(logged['qwen4'], logged['medgemma2']))} of {len(common)} windows differ); "
            f"logged call vs the model's table (loso_predictions): {n_diff_table['qwen4']} (Qwen4), "
            f"{n_diff_table['medgemma2']} (MedGemma 2) windows differ")
        if not same_folders:
            fail("the model's call per window differs between the two folders")
        call = OA.codes(table)
        cd = call == DET
        eq_q, eq_g = qd == cd, gd == cd
        pt, bb = boot.sums(subj, np.column_stack([eq_q, eq_g, np.ones(len(common))]))
        sq, sg = pt[0] / pt[2], pt[1] / pt[2]
        eq = {"qwen4": OA.est(sq, bb[:, 0] / bb[:, 2]), "medgemma2": OA.est(sg, bb[:, 1] / bb[:, 2]),
              "difference_qwen4_minus_medgemma2": OA.est(sq - sg, bb[:, 0] / bb[:, 2] - bb[:, 1] / bb[:, 2]),
              "n_equal": {"qwen4": int(eq_q.sum()), "medgemma2": int(eq_g.sum())},
              "model_calls_deteriorating": int(cd.sum()), "logged_call_differs_from_table": n_diff_table}
        res["equal_to_model_call"] = eq
        say(f"Agent B: share of windows in which the LLM's binary answer equals the model's binary call "
            f"(the model calls deteriorating in {int(cd.sum())} of {len(common)} windows)")
        say(f"  Qwen4 {pct(eq['qwen4'])} % ({eq['n_equal']['qwen4']}); MedGemma 2 {pct(eq['medgemma2'])} % "
            f"({eq['n_equal']['medgemma2']}); Qwen4 - MedGemma 2 {spct(eq['difference_qwen4_minus_medgemma2'])} points")
        say()
    result["arms"][arm] = res

say("The interval covers the sampling of patients only. One run per window and arm: the variation between two runs of")
say("the same arm is in the point values and not separated from them. No significance test, no multiplicity correction.")

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
json.dump(result, open(OUT / "result.json", "w"), indent=1)
