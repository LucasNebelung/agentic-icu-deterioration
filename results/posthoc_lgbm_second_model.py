"""POST HOC (oracle/protocol/bsc_freeze_2026-12-08.md, row of 2026-12-10): the LightGBM alone against Gemini 4 Hydrogen's labels and against the Oracle's,
on the 300 windows of the first 100 test patients. Uses the frozen script's own loaders and bootstrap. No agent result.

  python3 results/posthoc_lgbm_second_model.py > results/output/posthoc_lgbm_second_model/summary.txt

2026-12-14 (protocol row of that day): the folders are arguments; the defaults are the 300-window run above. All test patients:
  python3 results/posthoc_lgbm_second_model.py --hydrogen oracle/runs/second_model_hydrogen_test_all299 \
      --oracle-set oracle/runs/official_v2_test_agent > results/output/posthoc_lgbm_second_model_299/summary.txt
"""
import argparse
import sys, math
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "results"))
import official_analysis as OA
from sklearn.metrics import roc_auc_score, average_precision_score

ap = argparse.ArgumentParser()
ap.add_argument("--hydrogen", default="oracle/runs/second_model_hydrogen_test_first100_all")
ap.add_argument("--oracle-set", default="oracle/runs/official_v2_test_agent_first100")
ARGS = ap.parse_args()
hyd = OA.load_oracle_set(REPO / ARGS.hydrogen, True, "second model")
orc = OA.load_oracle_set(REPO / ARGS.oracle_set, True, "oracle")
lgbm = OA.load_lgbm(REPO / OA.DEFAULT_LGBM)
kept = sorted(w for w in orc["windows"] if orc["labels"].get(w) in OA.CLASSES and hyd["labels"].get(w) in OA.CLASSES and w in lgbm["p"])
print(f"windows: Oracle set {len(orc['windows'])}, Hydrogen set {len(hyd['windows'])}, with both labels and a reading {len(kept)}; "
      f"patients {len({orc['subject'][s] for s, _ in kept})}")
subj = np.array([orc["subject"][s] for s, _ in kept], dtype=int)
p = np.array([lgbm["p"][w] for w in kept])
call = OA.codes([lgbm["call"][w] for w in kept])
ref = {"Oracle": OA.codes([orc["labels"][w] for w in kept]), "Hydrogen": OA.codes([hyd["labels"][w] for w in kept])}
boot = OA.Bootstrap(subj)
f = lambda e, d=3: f"{e['value']:.{d}f} [{e['ci_low']:.{d}f}, {e['ci_high']:.{d}f}]"
res = {}
for name, r in ref.items():
    a = OA.auc(boot, subj, r, p)
    s = OA.score(boot, subj, r, {"LightGBM": call})["readers"]["LightGBM"]
    res[name] = (a, s)
    print(f"{name:9s}: deteriorating {int((r == OA.DET).sum())}/{len(r)}; AUROC {f(a['auroc'])}, AUPRC {f(a['auprc'])}; call: "
          f"balanced accuracy {f(s['balanced_accuracy'])}, sensitivity {f(s['sensitivity'])}, specificity {f(s['specificity'])}, "
          f"agreement {f(s['agreement_binary'])}, kappa {f(s['kappa_binary'])}")

# paired differences on the same resamples (Oracle - Hydrogen)
W = boot.W[:, boot.index(subj)]
def boot_stat(fn):
    out = np.full(OA.N_BOOT, np.nan)
    for b in range(OA.N_BOOT):
        k = W[b] > 0
        try:
            out[b] = fn(k, W[b][k])
        except ValueError:
            pass
    return out
yo, yh = (ref["Oracle"] == OA.DET).astype(int), (ref["Hydrogen"] == OA.DET).astype(int)
for label, metric in (("AUROC", roc_auc_score), ("AUPRC", average_precision_score)):
    d = boot_stat(lambda k, w: metric(yo[k], p[k], sample_weight=w) - metric(yh[k], p[k], sample_weight=w))
    point = metric(yo, p) - metric(yh, p)
    lo, hi = np.nanpercentile(d, [2.5, 97.5])
    print(f"{label} against the Oracle minus against Hydrogen: {point:+.3f} [{lo:+.3f}, {hi:+.3f}]")
cd = (call == OA.DET).astype(int)
def bacc(y, c, w):
    sens = (w * (c == 1) * (y == 1)).sum() / (w * (y == 1)).sum(); spec = (w * (c == 0) * (y == 0)).sum() / (w * (y == 0)).sum()
    return (sens + spec) / 2
d = boot_stat(lambda k, w: bacc(yo[k], cd[k], w) - bacc(yh[k], cd[k], w))
one = np.ones(len(p))
print(f"call, balanced accuracy against the Oracle minus against Hydrogen: {100*(bacc(yo, cd, one) - bacc(yh, cd, one)):+.1f} pts "
      f"[{100*np.nanpercentile(d, 2.5):+.1f}, {100*np.nanpercentile(d, 97.5):+.1f}]")

# where the two labellers differ: whose side is the model on?
groups = {"both deteriorating": (yo == 1) & (yh == 1), "only the Oracle deteriorating": (yo == 1) & (yh == 0),
          "only Hydrogen deteriorating": (yo == 0) & (yh == 1), "neither": (yo == 0) & (yh == 0)}
for g, m in groups.items():
    print(f"  {g:30s}: {int(m.sum()):3d} windows; model P(det) median {np.median(p[m]):.3f} (IQR {np.percentile(p[m], 25):.3f}-{np.percentile(p[m], 75):.3f}), "
          f"mean {p[m].mean():.3f}; model calls deteriorating in {int(cd[m].sum())} ({100*cd[m].mean():.0f} %)")
m = (yo != yh)
y_side = yo[m]                     # 1 = the Oracle said deteriorating (Hydrogen did not)
a = roc_auc_score(y_side, p[m])
d = boot_stat(lambda k, w: roc_auc_score(y_side[k[m]], p[m][k[m]], sample_weight=w[m[k]]) if True else None)
print(f"  discordant windows {int(m.sum())}: AUROC of the model's P(det) for 'the Oracle is the one who said deteriorating' {a:.3f} "
      f"[{np.nanpercentile(d, 2.5):.3f}, {np.nanpercentile(d, 97.5):.3f}] (0.50 = sides with neither)")
print(f"  the model's call equals the Oracle's label in {int((cd[m] == yo[m]).sum())} of the {int(m.sum())} discordant windows, Hydrogen's in {int((cd[m] == yh[m]).sum())}")
