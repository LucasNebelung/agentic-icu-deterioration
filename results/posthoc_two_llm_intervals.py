"""POST HOC (oracle/protocol/bsc_freeze_2026-12-08.md, row of 2026-12-11, written before this ran): B - A for the two
LLMs with the interval of the frozen analysis (95 %) and, from the same patient resamples, the interval adjusted for
two comparisons (97.5 %, Bonferroni). Needed once the thesis no longer names one LLM primary: RQ2 is then answered by
two comparisons of equal rank.

Loaders, pairing, metrics and bootstrap are the frozen script's. The script stops unless it reproduces each LLM's
official B - A with its 95 % interval.

    python3 results/posthoc_two_llm_intervals.py   # -> results/output/posthoc_two_llm_intervals/summary.txt, result.json
"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "results"))
import official_analysis as OA  # noqa: E402

OUT = REPO / "results/output/posthoc_two_llm_intervals"
FOLDERS = {"qwen4": "official_v2_qwen4", "medgemma2": "official_v2_medgemma2"}
NAMES = {"qwen4": "Qwen4", "medgemma2": "MedGemma 2"}
MEASURES = {"balanced_accuracy": "balanced accuracy", "sensitivity": "recall", "specificity": "specificity",
            "agreement_binary": "binary agreement"}
ADJUSTED = (1.25, 98.75)          # 97.5 %: Bonferroni for two comparisons, one per LLM
lines = []


def say(text=""):
    print(text)
    lines.append(text)


oracle = OA.load_oracle_set(REPO / OA.DEFAULT_ORACLE, True, "Oracle set")
lgbm = OA.load_lgbm(REPO / OA.DEFAULT_LGBM)
official = json.load(open(REPO / "results/output/official_analysis/analysis.json"))["models"]
result = {}
say("POST HOC: B - A per LLM, the official 95 % interval and the interval adjusted for two comparisons (97.5 %)")
say(f"patient bootstrap, {OA.N_BOOT} resamples, seed {OA.BOOTSTRAP_SEED}, percentile intervals from the same resamples\n")
for k, folder in FOLDERS.items():
    main = OA.load_agent_folder(OA.OUTPUTS / folder, "main", True)
    kept = OA.paired_set(OA.records(main), oracle, (main, "A"), (main, "B"), lgbm)[0]
    subj, ref, (a, b) = OA.window_arrays(kept, oracle, (main, "A"), (main, "B"))
    boot = OA.Bootstrap(subj)
    point, bs = boot.sums(subj, np.hstack([OA.bin_cols(ref, a), OA.bin_cols(ref, b)]))
    assert len(kept) == official[k]["analysis_set"]["windows"]
    say(f"== {NAMES[k]}: {len(kept)} windows of {len(boot.patients)} patients (points)")
    say(f"{'':20s}{'B - A':>8s}{'95 % (official)':>20s}{'97.5 % (adjusted)':>22s}{'resamples <= 0':>18s}")
    result[k] = {}
    for m, label in MEASURES.items():
        p = OA.bin_metric(point[4:8], m) - OA.bin_metric(point[0:4], m)
        d = OA.bin_metric(bs[:, 4:8], m) - OA.bin_metric(bs[:, 0:4], m)
        e = OA.est(p, d)
        off = official[k]["arms"]["differences"]["B - A"][m]
        for part in ("value", "ci_low", "ci_high"):
            assert abs(e[part] - off[part]) < 1e-12, (k, m, part, e[part], off[part])
        ok = np.isfinite(d)
        lo, hi = np.percentile(d[ok], ADJUSTED)
        share = float((d[ok] <= 0).mean())
        result[k][m] = {"value": e["value"], "ci95": [e["ci_low"], e["ci_high"]], "ci975": [float(lo), float(hi)],
                        "share_resamples_le_0": share, "share_resamples_ge_0": float((d[ok] >= 0).mean())}
        say(f"{label:20s}{100 * p:+8.1f}{f'[{100 * e['ci_low']:+.1f}, {100 * e['ci_high']:+.1f}]':>20s}"
            f"{f'[{100 * lo:+.1f}, {100 * hi:+.1f}]':>22s}{100 * share:>17.2f}%")
    say()
say("check: each LLM's official B - A is reproduced with its 95 % interval, for all four measures")
say("The intervals cover the sampling of patients only. One run per window and arm.")

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
json.dump({"per_llm": result, "adjusted_percentiles": ADJUSTED, "n_boot": OA.N_BOOT, "seed": OA.BOOTSTRAP_SEED},
          open(OUT / "result.json", "w"), indent=1)
