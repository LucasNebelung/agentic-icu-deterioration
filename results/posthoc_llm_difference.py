"""POST HOC (oracle/protocol/bsc_freeze_2026-12-08.md, row of 2026-12-10, written before this ran): the difference
between the two LLMs in the effect of the reading, (B - A on MedGemma 2) - (B - A on Qwen4), with a patient-bootstrap
interval. Balanced accuracy (the primary endpoint), recall, specificity and binary agreement.

Each LLM on its own official analysis set, the same patients drawn for both LLMs in every resample; sensitivity check
on the windows analysed for both. Loaders, pairing, metrics and bootstrap are the frozen script's. The script stops
unless it reproduces each LLM's official B - A with its interval and unless both sets hold the same patients.

    python3 results/posthoc_llm_difference.py      # -> results/output/posthoc_llm_difference/summary.txt, result.json
"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "results"))
import official_analysis as OA  # noqa: E402

OUT = REPO / "results/output/posthoc_llm_difference"
FOLDERS = {"qwen4": "official_v2_qwen4", "medgemma2": "official_v2_medgemma2"}
NAMES = {"qwen4": "Qwen4", "medgemma2": "MedGemma 2"}
MEASURES = {"balanced_accuracy": "balanced accuracy", "sensitivity": "recall", "specificity": "specificity",
            "agreement_binary": "binary agreement"}
lines = []


def say(text=""):
    print(text)
    lines.append(text)


def pts(e):
    return f"{100 * e['value']:+.1f} [{100 * e['ci_low']:+.1f}, {100 * e['ci_high']:+.1f}]"


def b_minus_a(boot, main, kept, oracle):
    """Point value and the 2,000 resampled values of B - A per measure, on the windows `kept`."""
    subj, ref, (a, b) = OA.window_arrays(kept, oracle, (main, "A"), (main, "B"))
    point, bs = boot.sums(subj, np.hstack([OA.bin_cols(ref, a), OA.bin_cols(ref, b)]))
    return {m: (OA.bin_metric(point[4:8], m) - OA.bin_metric(point[0:4], m),
                OA.bin_metric(bs[:, 4:8], m) - OA.bin_metric(bs[:, 0:4], m)) for m in MEASURES}


def difference(boot, mains, kept, oracle):
    per = {k: b_minus_a(boot, mains[k], kept[k], oracle) for k in FOLDERS}
    out = {k: {m: OA.est(*per[k][m]) for m in MEASURES} for k in FOLDERS}
    out["medgemma2 - qwen4"] = {m: OA.est(per["medgemma2"][m][0] - per["qwen4"][m][0],
                                          per["medgemma2"][m][1] - per["qwen4"][m][1]) for m in MEASURES}
    return out


oracle = OA.load_oracle_set(REPO / OA.DEFAULT_ORACLE, True, "Oracle set")
lgbm = OA.load_lgbm(REPO / OA.DEFAULT_LGBM)
official = json.load(open(REPO / "results/output/official_analysis/analysis.json"))["models"]
mains = {k: OA.load_agent_folder(OA.OUTPUTS / f, "main", True) for k, f in FOLDERS.items()}
kept = {k: OA.paired_set(OA.records(mains[k]), oracle, (mains[k], "A"), (mains[k], "B"), lgbm)[0] for k in FOLDERS}
patients = {k: {oracle["subject"][s] for s, _ in kept[k]} for k in FOLDERS}
assert patients["qwen4"] == patients["medgemma2"], "the two analysis sets do not hold the same patients"
boot = OA.Bootstrap(np.array([oracle["subject"][s] for s, _ in kept["qwen4"]], dtype=int))   # one set of resamples for both

say("POST HOC: the difference between the two LLMs in the effect of the reading, (B - A on MedGemma 2) - (B - A on Qwen4)")
say(f"patient bootstrap, {OA.N_BOOT} resamples, seed {OA.BOOTSTRAP_SEED}, percentile interval; the same patients drawn for both LLMs")
say(f"windows: Qwen4 {len(kept['qwen4'])}, MedGemma 2 {len(kept['medgemma2'])}, analysed for both "
    f"{len(set(kept['qwen4']) & set(kept['medgemma2']))}; patients {len(patients['qwen4'])} in each set")

main_result = difference(boot, mains, kept, oracle)
# the official B - A of each LLM, value and interval, must come out again
for k in FOLDERS:
    off = official[k]["arms"]["differences"]["B - A"]
    assert len(kept[k]) == official[k]["analysis_set"]["windows"]
    for m in MEASURES:
        for part in ("value", "ci_low", "ci_high"):
            assert abs(main_result[k][m][part] - off[m][part]) < 1e-12, (k, m, part, main_result[k][m][part], off[m][part])
say("check: each LLM's official B - A is reproduced with its interval, for all four measures\n")

common = sorted(set(kept["qwen4"]) & set(kept["medgemma2"]))
sens_result = difference(boot, mains, {k: common for k in FOLDERS}, oracle)
for title, res in (("Each LLM on its own official analysis set", main_result),
                   (f"Sensitivity check: the {len(common)} windows analysed for both LLMs", sens_result)):
    say(f"== {title} (points)")
    say(f"{'':22s}{'B - A, Qwen4':>24s}{'B - A, MedGemma 2':>24s}{'MedGemma 2 - Qwen4':>26s}")
    for m, label in MEASURES.items():
        say(f"{label:22s}{pts(res['qwen4'][m]):>24s}{pts(res['medgemma2'][m]):>24s}{pts(res['medgemma2 - qwen4'][m]):>26s}")
    say()
say("The interval covers the sampling of patients only. One run per window and arm: the variation between two runs of")
say("the same arm is in the point values and not separated from them.")

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
json.dump({"own_sets": main_result, "common_windows": sens_result, "n_common": len(common),
           "n_windows": {k: len(v) for k, v in kept.items()}, "n_patients": len(patients["qwen4"]),
           "n_boot": OA.N_BOOT, "seed": OA.BOOTSTRAP_SEED}, open(OUT / "result.json", "w"), indent=1)
