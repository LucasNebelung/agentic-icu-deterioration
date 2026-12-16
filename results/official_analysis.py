#!/usr/bin/env python3
"""Pre-specified analysis of the B.Sc. agent test: arm B (agent + the LightGBM model's reading) against arm A (agent
alone), both against the Oracle's reference labels. Written 2026-12-09 on validation data only, to be committed and
git-tagged with the freeze BEFORE the test labels are unsealed. Definitions: thesis 3.6 (Evaluation), 3.5.2 (label
quality), App. E, and the freeze record oracle/protocol/bsc_freeze_2026-12-08.md.

Environment: agent/.venv-wfdb/bin/python (numpy, pandas, scipy, scikit-learn, pyarrow; the system python3 has no
numpy). Run from the repository root:

    # THE real run, once, after the last agent run (test folders and test labels; refuses without --unseal), with the
    # second Oracle model of 3.5.2 (without --oracle-second it is left out):
    agent/.venv-wfdb/bin/python results/official_analysis.py --unseal \
        --oracle-second oracle/runs/second_model_hydrogen_test_retest

    # validation (folder names must carry the token 'val'; no --unseal):
    agent/.venv-wfdb/bin/python results/official_analysis.py \
        --run qwen4:main=official_v2_val_v22_qwen4 --run medgemma2:main=official_v2_val_v21_medgemma2 \
        --oracle-set oracle/runs/official_v2_val --oracle-retest oracle/runs/official_v1_val_retest \
        --oracle-retest-of oracle/runs/official_v1_val --out results/output/official_analysis_val

Inputs (defaults = the official test layout):
    --run MODEL:ROLE=FOLDER   agent outputs (agent/src/raw/evaluable_outputs/<FOLDER>, or a path), ROLE one of
                              main (arms A and B), repeat (A' and B'), p90 (arm A, lab results at the p90 turnaround).
                              The first model named is the primary one (Qwen4, decided 2026-12-09).
    --oracle-set DIR          the Oracle's reference labels (annotation_resolved.json per patient)
    --oracle-retest DIR       the Oracle's second run of the retest windows ('none' to skip)
    --oracle-retest-of DIR    the run the retest repeats (default: --oracle-set)
    --oracle-second DIR       optional: a second Oracle model on the retest windows (3.5.2), compared like the retest
    --lgbm-run DIR            lgbm_official_v2: loso_predictions.parquet (calibrated P(det), call) and model_card.json
    --out DIR                 results/output/official_analysis (git-ignored)

SEALING. Test outputs and test labels are sealed until the last agent run has finished. Without --unseal the script
refuses, before it reads any file, every agent folder and Oracle set whose name (as given and as resolved) does not
carry the token 'val' or carries a token starting with 'test' (official_v2_qwen4, *_repeat, *_p90, official_v2_medgemma2,
official_v2_test_agent*, oracle_validation_v6_test_retest, ...). Second line: an Oracle set listing a patient of a
split other than val/train, or a case file scored against a non-validation Oracle set, stops the run before anything
is computed. With --unseal it also refuses to analyse while runs are missing (no agent result is analysed before the
last run, 3.6), unless --allow-incomplete is given (then it is a deviation for the list in the freeze checklist).
The LightGBM predictions hold no test labels (y_true is NaN for the test part, asserted in the notebook) and y_true is
never read here.

WHAT IS COMPUTED, per agent model (primary first):
1. Exclusions, counted per window by the first reason in this order: no reference label, Oracle 'insufficient_data',
   no LightGBM reading for the window (expected 0: checked before arm B ran), run failed twice (failed_runs.json),
   boundary violation (non-empty boundary.violations or boundary.late_entry_accesses, mimic_clock.audit), not
   answered (case file without one of the three classes), not run (neither a case file nor a failure record). Each
   arm's own states are counted too. Analysis set = every remaining window (both arms answered): the largest complete
   set.
2. Primary endpoint: balanced accuracy (deteriorating vs stable + improving, against the Oracle), B - A on the same
   windows, with the differences in sensitivity and specificity beside it.
3. Secondary: agreement (binary and 3-class), precision and F1 of the deteriorating class, Cohen's kappa (binary and
   3-class, unweighted), each for A, B, the LightGBM model's call alone and B - A, B - LightGBM, A - LightGBM; the
   discordant windows per reference class with the exact McNemar test (check only); 3-class confusion matrices.
4. RQ1, how the agent reads: per reading tool the share of runs that called it, and among the windows the Oracle
   called deteriorating the share among the misses against the share among the hits (difference with CI).
5. LightGBM alone on the same windows: AUROC and AUPRC of the calibrated P(deteriorating) and its call's metrics; the
   0.83 rule (3.6) is read off the AUROC point estimate on the primary model's analysis set (also reported on every
   agent window with a valid reference label).
6. RQ3 (exploratory, CIs, no tests): review (tool calls per run, B against A), deference (windows where the model's
   call differs from A's answer: share in which B gave the model's answer, model right / wrong; binary first, 3-class
   beside), confidence (B - A in agreement within the bins of the calibrated P(det) at model_card.json rq3_bins,
   low p < e1, middle e1 <= p < e2, high p >= e2, with the number of deteriorating windows per bin), and by organ
   system (added 2026-12-09, before the unsealing): among the windows the
   Oracle called deteriorating, per domain it judged deteriorating in the same window (hemodynamic, respiratory,
   renal_metabolic, neurological; 'any' = the domain among others, 'only' = the only deteriorating domain; plus
   those naming none), the recall of A and B, B - A paired, the model's recall, and the windows only A or only B
   recognised. The model reads neither the neurological examination nor laboratory results. A stratum with fewer
   than MIN_STRATUM_WINDOWS (10) deteriorating windows reports counts only (recognised by A, by B, by the model, only
   A, only B), no recall and no CI (decided 2026-12-09, before the unsealing).
7. Reliability: A against A' and B against B' (agreement, kappa; and the balanced accuracy of each against the Oracle,
   A' - A and B' - B), with B - A on the same windows; the Oracle's retest against its first run (agreement, kappa,
   the retest's balanced accuracy against the first run = the noise of the reference); optionally a second model.
8. p90 sensitivity: arm A at the p90 release against arm A (p50) on the shared windows, balanced accuracy difference
   (p90 - p50) and the agreement between the two.

Statistics: 95 % confidence intervals from a patient-level bootstrap (patients = subject_id, resampled with
replacement, as many as the set holds), N_BOOT = 2,000 resamples drawn once per analysis set from the fixed
BOOTSTRAP_SEED and shared by every metric and paired difference of that set, percentile intervals (2.5th and 97.5th,
linear interpolation), point estimates on the original windows. A resample in which a metric is undefined (e.g. no
deteriorating window drawn) is left out of that metric's percentiles and counted (boot_undefined). The exact McNemar
test is scipy's two-sided binomial test on the discordant windows (p = 1 without discordant windows).

Outputs (aggregates only, no stay or subject ids) in --out: analysis.json (everything), estimates.csv (every estimate
with its CI, one row each), exclusions.csv, discordance.csv, confusion.csv, rq3_bins.csv, rq3_domains.csv, tool_reading.csv and
summary.txt (the same text as stdout). The output depends only on the inputs and the commit: running twice gives
byte-identical files.
"""
import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import average_precision_score, roc_auc_score

# ---- fixed before the unsealing ---------------------------------------------------------------------------------
BOOTSTRAP_SEED = 20261209          # the bootstrap seed of thesis 3.7 ("the seeds"); never changed after the freeze
N_BOOT = 2000
CI_PERCENTILES = (2.5, 97.5)
AUROC_RULE = 0.83                  # 3.6: the lower CI limit of the model's AUROC on its own test patients

REPO = Path(__file__).resolve().parents[1]
OUTPUTS = REPO / "agent/src/raw/evaluable_outputs"
ORACLE_RUNS = REPO / "oracle/runs"
DEFAULT_RUNS = ("qwen4:main=official_v2_qwen4", "qwen4:repeat=official_v2_qwen4_repeat",
                "qwen4:p90=official_v2_qwen4_p90",
                "medgemma2:main=official_v2_medgemma2", "medgemma2:repeat=official_v2_medgemma2_repeat")
DEFAULT_ORACLE = "oracle/runs/official_v2_test_agent"
DEFAULT_RETEST = "oracle/runs/official_v2_test_agent_retest"
DEFAULT_LGBM = "lightgbm_deterioration_model/runs/lgbm_official_v2"
DEFAULT_OUT = "results/output/official_analysis"

CLASSES = ("improving", "stable", "deteriorating")
DET = CLASSES.index("deteriorating")
INSUFFICIENT = "insufficient_data"
ROLES = ("main", "repeat", "p90")
NOT_READING = frozenset({"Finish", "Plan", "DeteriorationModel"})
HANDOFF = "with the handoff"           # status-v22: arm B's reading, logged once before any tool call, not a call
P_TOLERANCE = 0.0006                   # the logged reading's P(det) is rounded to 3 decimals
EXCLUSION_ORDER = ("no_reference_label", "insufficient_data", "no_model_reading",
                   "failed_twice", "boundary_violation", "not_answered", "not_run")
RUN_REASONS = ("failed_twice", "boundary_violation", "not_answered", "not_run")
BIN_METRICS = ("balanced_accuracy", "sensitivity", "specificity", "agreement_binary", "precision", "f1",
               "kappa_binary", "called_deteriorating")
TRI_METRICS = ("agreement_3class", "kappa_3class")
METRICS = BIN_METRICS + TRI_METRICS
BIN_NAMES = ("low", "middle", "high")
DOMAINS = ("hemodynamic", "respiratory", "renal_metabolic", "neurological")   # the Oracle's domain_status
# RQ3 by organ system: a stratum with fewer deteriorating windows than this reports counts only, no recall and no CI
# (decided 2026-12-09, before the unsealing). In tiny strata the patient bootstrap gives intervals of
# zero width or none at all (validation: a 2-window stratum read "100 % [100, 100]").
MIN_STRATUM_WINDOWS = 10


# ---- sealing ----------------------------------------------------------------------------------------------------
def is_validation_name(name):
    """A validation folder or set carries the token 'val' (official_v2_val, official_v2_val_v22_qwen4,
    official_v1_val_retest) and no token starting with 'test' (official_v2_test_agent_retest)."""
    tokens = [t for t in re.split(r"[^a-z0-9]+", str(name).lower()) if t]
    return "val" in tokens and not any(t.startswith("test") for t in tokens)


def guard(path, what, unseal):
    """Refuse a sealed input by its name, as given and as resolved, before anything in it is read."""
    if unseal:
        return
    names = {Path(path).name, Path(path).resolve().name}
    if not all(is_validation_name(n) for n in names):
        raise SystemExit(f"REFUSED ({what}): {path} is not a validation folder by its name (it needs the token 'val' "
                         "and no token starting with 'test'). Test outputs and test labels are sealed; --unseal is for the one real run "
                         "after the last agent run.")


def resolve(spec, base):
    p = Path(spec).expanduser()
    if p.is_absolute():
        return p
    if "/" not in str(spec):
        return base / spec
    return Path.cwd() / p if (Path.cwd() / p).exists() else REPO / p


# ---- loading ----------------------------------------------------------------------------------------------------
def load_agent_folder(path, role, unseal):
    """Every case file of one output folder (both arms) and its failed_runs.json. None if the folder does not exist."""
    guard(path, f"agent outputs, role {role}", unseal)
    if not path.is_dir():
        return None
    runs, notes = {}, Counter()
    for f in sorted(path.glob("case_*.json")):
        data = json.loads(f.read_text())
        meta, status = data.get("metadata") or {}, data.get("status") or {}
        oracle = status.get("oracle") or {}
        source = oracle.get("source_run")
        if not unseal and source is not None and not is_validation_name(source):
            raise SystemExit(f"REFUSED: {path.name} holds runs scored against the Oracle set {source!r}, which is not "
                             "a validation set. Test labels are sealed.")
        stay, t, arm = int(meta["icustay_id"]), int(meta["prediction_time_minutes"]), str(meta["arm"])
        if f.name != f"case_{stay}_realistic_t{t}_status_none{'' if arm == 'A' else '_arm' + arm}.json":
            notes["case files whose name differs from their metadata"] += 1
        if (stay, t, arm) in runs:
            raise SystemExit(f"{path.name}: two case files for one window and arm")
        label = ((status.get("student") or {}).get("patient_status") or {}).get("label")
        boundary = data.get("boundary")
        if not isinstance(boundary, dict) or "violations" not in boundary:
            notes["case files without a boundary audit"] += 1
            boundary = boundary if isinstance(boundary, dict) else {}
        log = data.get("tool_log") or []
        handoff = [(e.get("data") or {}).get("shown") == HANDOFF for e in log]
        reading = next(((e.get("data") or {}) for e in log if e.get("tool") == "DeteriorationModel"), {})
        calls = [e.get("tool") for e, h in zip(log, handoff) if not h]
        prov = meta.get("status_prompt_provenance") or {}
        runs[(stay, t, arm)] = {
            "subject": meta.get("subject_id"),
            "label": label if label in CLASSES else None,
            "answered": bool(meta.get("answered", True)) and label in CLASSES,
            "violation": bool(boundary.get("violations")) or bool(boundary.get("late_entry_accesses")),
            # the agent's own tool calls (refused Finish calls included, the reading shown with the handoff not)
            "tool_calls": meta["tool_calls"] if isinstance(meta.get("tool_calls"), int) else len(calls),
            "reading_calls": [c for c in calls if c not in NOT_READING],
            "offered_reading": [c for c in meta.get("tools_offered") or [] if c not in NOT_READING],
            "handoff_reading": any(handoff),
            "logged_call": reading.get("call"),
            "logged_p": (reading.get("p") or {}).get("det"),
            "prompt": prov.get("status_prompt_version"),
            "model": meta.get("model"),
            "availability": meta.get("availability_rule"),
            "forced": meta.get("forced_finish") is not None,
            "oracle_case_label": (oracle.get("patient_status") or {}).get("label"),
        }
    failed = {}
    if (path / "failed_runs.json").exists():
        for e in json.loads((path / "failed_runs.json").read_text()):
            failed[(int(e["icustay_id"]), int(e["cutoff"]), str(e["arm"]))] = str(e.get("reason"))
    notes["listed as failed twice but with a case file (failure counts)"] = len(set(failed) & set(runs))
    prompts = Counter(r["prompt"] for r in runs.values())
    models = Counter(r["model"] for r in runs.values())
    if len(prompts) > 1 or len(models) > 1:
        raise SystemExit(f"{path.name}: runs of more than one prompt version or model ({dict(prompts)}, "
                         f"{dict(models)}); one folder must hold one setup")
    return {"name": path.name, "path": str(path), "role": role, "runs": runs, "failed": failed,
            "prompt": next(iter(prompts), None), "model": next(iter(models), None),
            "availability": sorted({str(r["availability"]) for r in runs.values()}),
            "cases": dict(sorted(Counter(k[2] for k in runs).items())),
            "failed_twice": dict(sorted(Counter(k[2] for k in failed).items())),
            "notes": {k: v for k, v in notes.items() if v}}


def records(folder, arm=None):
    """Windows (stay, t) with a case file or a failure record, of one arm or of any."""
    return {(s, t) for s, t, a in list(folder["runs"]) + list(folder["failed"]) if arm in (None, a)}


def run_state(folder, stay, t, arm):
    key = (stay, t, arm)
    if key in folder["failed"]:
        return "failed_twice"
    run = folder["runs"].get(key)
    if run is None:
        return "not_run"
    if run["violation"]:
        return "boundary_violation"
    return "ok" if run["answered"] else "not_answered"


def load_oracle_set(path, unseal, what):
    """The Oracle's labels per (stay, window end) from annotation_resolved.json (annotation.json if absent)."""
    guard(path, what, unseal)
    manifest = json.loads((path / "manifest.json").read_text())
    patients = manifest.get("patients") or []
    splits = {str(p.get("split")) for p in patients}
    if not unseal and splits - {"val", "train"}:
        raise SystemExit(f"REFUSED ({what}): {path.name} lists patients of split(s) {sorted(splits - {'val', 'train'})}."
                         " Test labels are sealed.")
    labels, domains, subject, windows, notes = {}, {}, {}, set(), Counter()
    for p in patients:
        stay = int(p["icustay_id"])
        subject[stay] = int(p["subject_id"])
        windows |= {(stay, int(e)) for e in p.get("window_ends_min") or []}
        folder = path / p["alias"]
        annotation = next((folder / n for n in ("annotation_resolved.json", "annotation.json")
                           if (folder / n).exists()), None)
        if annotation is None:
            notes["patients without an annotation"] += 1
            continue
        if (folder / "annotation_run.json").exists() and \
                json.loads((folder / "annotation_run.json").read_text()).get("status") != "valid":
            notes["patients whose annotation run is not 'valid' (their labels are used)"] += 1
        for w in json.loads(annotation.read_text()).get("windows") or []:
            m = re.fullmatch(r"w(\d+)", str(w.get("window_id")))
            if m:
                labels[(stay, int(m.group(1)))] = (w.get("patient_status") or {}).get("label")
                ds = w.get("domain_status") or {}
                domains[(stay, int(m.group(1)))] = frozenset(
                    d for d in DOMAINS if (ds.get(d) or {}).get("label") == "deteriorating")
    return {"name": path.name, "path": str(path), "labels": labels, "domains": domains, "subject": subject,
            "windows": windows,
            "patients": len(patients), "notes": {k: v for k, v in notes.items() if v}}


def load_lgbm(run_dir):
    """Calibrated P(deteriorating) and the 3-class call per agent window; the RQ3 bin limits. y_true is never read."""
    card = json.loads((run_dir / "model_card.json").read_text())
    edges = [float(x) for x in card["rq3_bins"]["edges"]]
    table = pd.read_parquet(run_dir / "loso_predictions.parquet",
                            columns=["icustay_id", "end_min", "kind", "p_det", "call"])
    table = table[table.kind == "window"]
    if table.duplicated(["icustay_id", "end_min"]).any():
        raise SystemExit("loso_predictions.parquet: two readings for one window")
    keys = list(zip(table.icustay_id.astype(int), table.end_min.astype(int)))
    return {"path": str(run_dir), "edges": edges, "edges_rule": card["rq3_bins"].get("rule"),
            "p": dict(zip(keys, table.p_det.astype(float))), "call": dict(zip(keys, table["call"].astype(str)))}


# ---- statistics -------------------------------------------------------------------------------------------------
class Bootstrap:
    """N_BOOT resamples of the patients of one analysis set, with replacement, from BOOTSTRAP_SEED. Every metric and
    difference computed on the set uses the same resamples."""

    def __init__(self, subjects):
        self.patients = sorted(set(int(s) for s in subjects))
        self.pos = {s: i for i, s in enumerate(self.patients)}
        n = len(self.patients)
        draws = np.random.default_rng(BOOTSTRAP_SEED).integers(0, n, size=(N_BOOT, n)) if n else np.zeros((N_BOOT, 0), int)
        self.W = np.stack([np.bincount(row, minlength=n) for row in draws]).astype(float)

    def index(self, subj):
        return np.array([self.pos[int(s)] for s in subj], dtype=int)

    def sums(self, subj, X):
        """Column sums over the windows (point) and over each resample (N_BOOT rows)."""
        X = np.asarray(X, dtype=float).reshape(len(subj), -1)
        per = np.zeros((len(self.patients), X.shape[1]))
        np.add.at(per, self.index(subj), X)
        return per.sum(0), self.W @ per


def est(point, boot):
    point, boot = float(point), np.asarray(boot, dtype=float)
    ok = np.isfinite(boot)
    lo, hi = np.percentile(boot[ok], CI_PERCENTILES) if ok.any() else (math.nan, math.nan)
    return {"value": point if math.isfinite(point) else None, "ci_low": float(lo) if math.isfinite(lo) else None,
            "ci_high": float(hi) if math.isfinite(hi) else None, "boot_undefined": int((~ok).sum())}


def bin_cols(ref, pred):
    y, p = ref == DET, pred == DET
    return np.column_stack([y & p, ~y & p, y & ~p, ~y & ~p]).astype(float)       # tp fp fn tn


def tri_cols(ref, pred):
    M = np.zeros((len(ref), 9))
    M[np.arange(len(ref)), 3 * ref + pred] = 1.0                                   # rows: reference, columns: answer
    return M


def bin_metric(S, name):
    tp, fp, fn, tn = (S[..., i] for i in range(4))
    n = tp + fp + fn + tn
    with np.errstate(divide="ignore", invalid="ignore"):
        value = {
            "sensitivity": lambda: tp / (tp + fn),
            "specificity": lambda: tn / (tn + fp),
            "balanced_accuracy": lambda: (tp / (tp + fn) + tn / (tn + fp)) / 2,
            "agreement_binary": lambda: (tp + tn) / n,
            "precision": lambda: tp / (tp + fp),
            "f1": lambda: 2 * tp / (2 * tp + fp + fn),
            "kappa_binary": lambda: kappa((tp + tn) / n, ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / n ** 2),
            "prevalence": lambda: (tp + fn) / n,
            "called_deteriorating": lambda: (tp + fp) / n,
        }[name]()
    return np.where(np.isfinite(value), value, np.nan)


def tri_metric(S, name):
    M = S.reshape(S.shape[:-1] + (3, 3))
    n = M.sum(axis=(-2, -1))
    with np.errstate(divide="ignore", invalid="ignore"):
        po = np.trace(M, axis1=-2, axis2=-1) / n
        value = po if name == "agreement_3class" else kappa(po, (M.sum(-1) * M.sum(-2)).sum(-1) / n ** 2)
    return np.where(np.isfinite(value), value, np.nan)


def kappa(po, pe):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(1 - pe > 1e-12, (po - pe) / (1 - pe), np.nan)


def metric(S, offset, name):
    if name in BIN_METRICS or name == "prevalence":
        return bin_metric(S[..., offset:offset + 4], name)
    return tri_metric(S[..., offset + 4:offset + 13], name)


def score(boot, subj, ref, readers, diffs=()):
    """Each reader's metrics against the reference and the paired differences (second - first), one resample set."""
    names = list(readers)
    X = np.hstack([np.hstack([bin_cols(ref, readers[n]), tri_cols(ref, readers[n])]) for n in names])
    point, bs = boot.sums(subj, X)
    off = {n: 13 * i for i, n in enumerate(names)}
    return {
        "n_windows": int(len(ref)), "n_patients": int(len(set(subj))), "n_deteriorating": int((ref == DET).sum()),
        "prevalence": est(metric(point, 0, "prevalence"), metric(bs, 0, "prevalence")),
        "readers": {n: {m: est(metric(point, off[n], m), metric(bs, off[n], m)) for m in METRICS} for n in names},
        "differences": {f"{b} - {a}": {m: est(metric(point, off[b], m) - metric(point, off[a], m),
                                              metric(bs, off[b], m) - metric(bs, off[a], m)) for m in METRICS}
                        for a, b in diffs}}


def concordance(boot, subj, x, y):
    """Agreement and kappa between two readers (no reference); the count of windows where they differ."""
    X = np.hstack([bin_cols(x, y), tri_cols(x, y)])
    point, bs = boot.sums(subj, X)
    out = {"n_windows": int(len(x)), "n_patients": int(len(set(subj)))}
    out.update({m: est(metric(point, 0, m), metric(bs, 0, m))
                for m in ("agreement_binary", "kappa_binary", "agreement_3class", "kappa_3class")})
    out["binary_answers_differ"] = int(((x == DET) != (y == DET)).sum())
    out["3class_answers_differ"] = int((x != y).sum())
    return out


def proportion(boot, subj, num, den):
    point, bs = boot.sums(subj, np.column_stack([num, den]))
    with np.errstate(divide="ignore", invalid="ignore"):
        return {**est(point[0] / point[1] if point[1] else math.nan, bs[:, 0] / bs[:, 1]),
                "numerator": float(point[0]), "denominator": float(point[1])}


def proportion_diff(boot, subj, num1, den1, num2, den2):
    """num2/den2 - num1/den1, both from the same resamples."""
    point, bs = boot.sums(subj, np.column_stack([num1, den1, num2, den2]))
    with np.errstate(divide="ignore", invalid="ignore"):
        p = point[2] / point[3] - point[0] / point[1] if point[1] and point[3] else math.nan
        return est(p, bs[:, 2] / bs[:, 3] - bs[:, 0] / bs[:, 1])


def auc(boot, subj, ref, p):
    """AUROC and AUPRC of P(deteriorating) against the binary reference; resamples as integer sample weights."""
    y = (ref == DET).astype(int)
    if len(y) == 0 or y.min() == y.max():
        return {"auroc": est(math.nan, [math.nan]), "auprc": est(math.nan, [math.nan])}
    W = boot.W[:, boot.index(subj)]
    roc, ap = np.full(N_BOOT, np.nan), np.full(N_BOOT, np.nan)
    for b in range(N_BOOT):
        keep = W[b] > 0
        if y[keep].min() == y[keep].max():
            continue
        roc[b] = roc_auc_score(y[keep], p[keep], sample_weight=W[b][keep])
        ap[b] = average_precision_score(y[keep], p[keep], sample_weight=W[b][keep])
    return {"auroc": est(roc_auc_score(y, p), roc), "auprc": est(average_precision_score(y, p), ap)}


def mcnemar_by_class(ref, first, second, names=("A", "B")):
    """The discordant windows within each binary reference class and the exact McNemar test (a check only)."""
    rows, det_ref = [], ref == DET
    for cls, mask, part in (("deteriorating", det_ref, "sensitivity"), ("not deteriorating", ~det_ref, "specificity")):
        r1 = ((first == DET) == det_ref)[mask]
        r2 = ((second == DET) == det_ref)[mask]
        only1, only2 = int((r1 & ~r2).sum()), int((~r1 & r2).sum())
        rows.append({"reference": cls, "part_of": part, "windows": int(mask.sum()), "both_right": int((r1 & r2).sum()),
                     f"only_{names[0]}_right": only1, f"only_{names[1]}_right": only2,
                     "both_wrong": int((~r1 & ~r2).sum()),
                     "mcnemar_exact_p": float(binomtest(min(only1, only2), only1 + only2, 0.5).pvalue)
                     if only1 + only2 else 1.0})
    by3 = [{"reference": CLASSES[c], "windows": int((ref == c).sum()),
            "binary_answers_differ": int((((first == DET) != (second == DET)) & (ref == c)).sum()),
            "3class_answers_differ": int(((first != second) & (ref == c)).sum())} for c in range(3)]
    return {"by_binary_reference": rows, "by_3class_reference": by3}


def confusion(ref, pred):
    M = np.zeros((3, 3), dtype=int)
    np.add.at(M, (ref, pred), 1)
    return {f"reference_{CLASSES[i]}": {f"answer_{CLASSES[j]}": int(M[i, j]) for j in range(3)} for i in range(3)}


# ---- window sets ------------------------------------------------------------------------------------------------
def paired_set(universe, oracle, first, second, lgbm=None):
    """The windows of `universe` where the reference is one of the three classes and both runs (folder, arm) are
    valid; the others counted by their first reason (EXCLUSION_ORDER) and each run's own state."""
    first_reason, states = Counter(), {"first": Counter(), "second": Counter()}
    kept = []
    for stay, t in sorted(universe):
        label = oracle["labels"].get((stay, t))
        s1, s2 = run_state(first[0], stay, t, first[1]), run_state(second[0], stay, t, second[1])
        states["first"][s1] += 1
        states["second"][s2] += 1
        reasons = ["no_reference_label"] if label not in CLASSES + (INSUFFICIENT,) else \
            ["insufficient_data"] if label == INSUFFICIENT else []
        if lgbm is not None and (stay, t) not in lgbm["p"]:
            reasons.append("no_model_reading")
        reasons += [r for r in RUN_REASONS if r in (s1, s2)]
        if reasons:
            first_reason[reasons[0]] += 1
        else:
            kept.append((stay, t))
    order = EXCLUSION_ORDER if lgbm is not None else tuple(r for r in EXCLUSION_ORDER if r != "no_model_reading")
    return kept, {"windows_with_a_record": len(universe),
                  "excluded_by_first_reason": {r: first_reason[r] for r in order},
                  "excluded": sum(first_reason.values()), "analysed": len(kept),
                  "run_states": {k: dict(sorted(v.items())) for k, v in states.items()}}


def codes(labels):
    return np.array([CLASSES.index(x) for x in labels], dtype=int)


def window_arrays(kept, oracle, *sources):
    """subject, reference and each source's answer (folder, arm) as arrays over the kept windows."""
    subj = np.array([oracle["subject"][s] for s, _ in kept], dtype=int)
    ref = codes([oracle["labels"][w] for w in kept]) if kept else np.zeros(0, int)
    answers = [codes([f["runs"][(s, t, arm)]["label"] for s, t in kept]) if kept else np.zeros(0, int)
               for f, arm in sources]
    return subj, ref, answers


# ---- the analyses -----------------------------------------------------------------------------------------------
def analyse_model(name, folders, oracle, lgbm, primary):
    main = folders["main"]
    universe = records(main)
    kept, excl = paired_set(universe, oracle, (main, "A"), (main, "B"), lgbm)
    excl["oracle_set_windows_without_a_record"] = {arm: len(oracle["windows"] - records(main, arm)) for arm in "AB"}
    excl["records_outside_the_oracle_set"] = len(universe - oracle["windows"])
    subj, ref, (a, b) = window_arrays(kept, oracle, (main, "A"), (main, "B"))
    out = {"model": main["model"], "prompt": main["prompt"], "primary_model": primary,
           "folders": {r: {k: f[k] for k in ("name", "model", "prompt", "availability", "cases", "failed_twice", "notes")}
                       for r, f in folders.items()},
           "exclusions": excl}
    if not kept:
        out["note"] = "no window left to analyse"
        return out
    boot = Bootstrap(subj)
    call = codes([lgbm["call"][w] for w in kept])
    p = np.array([lgbm["p"][w] for w in kept])
    out["analysis_set"] = {"windows": len(kept), "patients": len(set(subj)), "deteriorating": int((ref == DET).sum()),
                           "windows_per_patient": {str(k): v for k, v in sorted(Counter(Counter(subj).values()).items())}}
    out["arms"] = score(boot, subj, ref, {"A": a, "B": b, "LightGBM": call},
                        diffs=[("A", "B"), ("LightGBM", "B"), ("LightGBM", "A")])
    d = out["arms"]["differences"]["B - A"]
    out["primary_endpoint"] = {"balanced_accuracy_B_minus_A": d["balanced_accuracy"],
                               "sensitivity_B_minus_A": d["sensitivity"], "specificity_B_minus_A": d["specificity"],
                               "A": out["arms"]["readers"]["A"]["balanced_accuracy"],
                               "B": out["arms"]["readers"]["B"]["balanced_accuracy"]}
    out["discordance"] = mcnemar_by_class(ref, a, b)
    out["confusion"] = {"A": confusion(ref, a), "B": confusion(ref, b), "LightGBM": confusion(ref, call)}
    runs_a = [main["runs"][(s, t, "A")] for s, t in kept]
    runs_b = [main["runs"][(s, t, "B")] for s, t in kept]
    out["tool_reading"] = {arm: tool_reading(boot, subj, ref, x, rs)
                           for arm, x, rs in (("A", a, runs_a), ("B", b, runs_b))}
    lg = auc(boot, subj, ref, p)
    lg["rule"] = rule_verdict(lg["auroc"]["value"])
    out["lightgbm_alone"] = lg
    out["rq3"] = rq3(boot, subj, ref, a, b, call, p, lgbm["edges"], runs_a, runs_b)
    out["rq3"]["by_domain"] = rq3_domains(boot, subj, ref, a, b, call,
                                          [oracle["domains"].get(w, frozenset()) for w in kept])
    if folders.get("repeat"):
        out["repeat"] = repeat(main, folders["repeat"], oracle, kept)
    if folders.get("p90"):
        out["p90"] = p90(main, folders["p90"], oracle)
    return out


def rule_verdict(value):
    if value is None:
        return "AUROC undefined"
    return (f"AUROC {value:.3f} >= {AUROC_RULE}: a B - A without a detectable difference means no benefit from an "
            "informative model" if value >= AUROC_RULE else
            f"AUROC {value:.3f} < {AUROC_RULE}: the result answers only whether a weak model helps")


def tool_reading(boot, subj, ref, pred, runs):
    """RQ1: share of runs that called each reading tool; among the Oracle's deteriorating windows the share among
    the misses against the share among the hits."""
    tools = sorted({t for r in runs for t in r["offered_reading"]} | {t for r in runs for t in r["reading_calls"]})
    det_ref = ref == DET
    miss, hit = det_ref & (pred != DET), det_ref & (pred == DET)
    rows = []
    for tool in tools:
        called = np.array([tool in r["reading_calls"] for r in runs])
        rows.append({"tool": tool, "share_of_runs": proportion(boot, subj, called, np.ones(len(called))),
                     "misses": int(miss.sum()), "misses_called": int((miss & called).sum()),
                     "hits": int(hit.sum()), "hits_called": int((hit & called).sum()),
                     "share_misses_minus_hits": proportion_diff(boot, subj, hit & called, hit, miss & called, miss)})
    return rows


def rq3(boot, subj, ref, a, b, call, p, edges, runs_a, runs_b):
    det_ref = ref == DET
    # review: the agent's tool calls per run, B against A
    calls = {arm: np.array([r["tool_calls"] for r in rs], float) for arm, rs in (("A", runs_a), ("B", runs_b))}
    reads = {arm: np.array([len(r["reading_calls"]) for r in rs], float) for arm, rs in (("A", runs_a), ("B", runs_b))}
    one = np.ones(len(ref))
    review = {}
    for what, x in (("tool_calls_per_run", calls), ("reading_tool_calls_per_run", reads)):
        review[what] = {"A": proportion(boot, subj, x["A"], one), "B": proportion(boot, subj, x["B"], one),
                        "B - A": proportion(boot, subj, x["B"] - x["A"], one),
                        "median_A": float(np.median(x["A"])), "median_B": float(np.median(x["B"]))}
    # deference: where the model's call differs from A's answer, how often B gives the model's answer
    deference = {}
    for scale, m_, a_, b_, r_ in (("binary", call == DET, a == DET, b == DET, det_ref), ("3class", call, a, b, ref)):
        differs, right, follows = m_ != a_, m_ == r_, b_ == m_
        deference[scale] = {
            "model_differs_from_A": int(differs.sum()),
            "B_gives_model_answer_model_right": proportion(boot, subj, differs & right & follows, differs & right),
            "B_gives_model_answer_model_wrong": proportion(boot, subj, differs & ~right & follows, differs & ~right),
            "B_gives_model_answer_all": proportion(boot, subj, differs & follows, differs),
            "B_differs_from_A_where_model_agrees_with_A": proportion(boot, subj, ~differs & (b_ != a_), ~differs)}
    # confidence: B - A in agreement within the bins of the calibrated P(deteriorating)
    k = np.digitize(p, edges)                       # 0: p < e1, 1: e1 <= p < e2, 2: p >= e2 (as the notebook's bin_of)
    limits = (f"p < {edges[0]}", f"{edges[0]} <= p < {edges[1]}", f"p >= {edges[1]}")
    bins = []
    for i, name in enumerate(BIN_NAMES):
        m = k == i
        row = {"bin": name, "limits": limits[i], "windows": int(m.sum()), "patients": int(len(set(subj[m]))),
               "deteriorating": int((m & det_ref).sum()), "model_calls_deteriorating": int((m & (call == DET)).sum())}
        for scale, ca, cb in (("binary", (a == DET) == det_ref, (b == DET) == det_ref), ("3class", a == ref, b == ref)):
            row[f"agreement_{scale}_A"] = proportion(boot, subj, m & ca, m)
            row[f"agreement_{scale}_B"] = proportion(boot, subj, m & cb, m)
            row[f"agreement_{scale}_B_minus_A"] = proportion_diff(boot, subj, m & ca, m, m & cb, m)
        bins.append(row)
    return {"review": review, "deference": deference, "bins": bins}


def rq3_domains(boot, subj, ref, a, b, call, doms):
    """RQ3 by organ system: among the reference's deteriorating windows, per domain the Oracle judged deteriorating in
    the same window, how often A, B and the model alone recognised the deterioration (binary), and B - A paired."""
    det_ref = ref == DET
    a_det, b_det, m_det = a == DET, b == DET, call == DET
    has = {d: np.array([d in s for s in doms], bool) for d in DOMAINS}
    n_dom = np.array([len(s) for s in doms], int)
    strata = [(f"{d} (any)", d, "any", det_ref & has[d]) for d in DOMAINS] + \
             [(f"{d} (only)", d, "only", det_ref & has[d] & (n_dom == 1)) for d in DOMAINS] + \
             [("no domain named", None, "none", det_ref & (n_dom == 0))]
    rows = []
    for name, domain, mode, m in strata:
        estimated = int(m.sum()) >= MIN_STRATUM_WINDOWS
        rows.append({"stratum": name, "domain": domain, "mode": mode, "windows": int(m.sum()),
                     "patients": int(len(set(subj[m]))), "estimated": estimated,
                     "recognised_A": int((m & a_det).sum()), "recognised_B": int((m & b_det).sum()),
                     "recognised_LightGBM": int((m & m_det).sum()),
                     "recall_A": proportion(boot, subj, m & a_det, m) if estimated else None,
                     "recall_B": proportion(boot, subj, m & b_det, m) if estimated else None,
                     "recall_B_minus_A": proportion_diff(boot, subj, m & a_det, m, m & b_det, m) if estimated else None,
                     "recall_LightGBM": proportion(boot, subj, m & m_det, m) if estimated else None,
                     "only_A_recognised": int((m & a_det & ~b_det).sum()),
                     "only_B_recognised": int((m & b_det & ~a_det).sum()),
                     "model_called_not_deteriorating": int((m & ~m_det).sum())})
    return rows


def repeat(main, rep, oracle, primary_kept):
    """The agent's own noise: each arm against its second run on the same windows; B - A on these windows."""
    out = {}
    for arm in ("A", "B"):
        kept, excl = paired_set(records(rep), oracle, (main, arm), (rep, arm))     # windows of either arm
        out[arm] = {"exclusions": excl}
        if not kept:
            continue
        subj, ref, (x, y) = window_arrays(kept, oracle, (main, arm), (rep, arm))
        boot = Bootstrap(subj)
        out[arm]["between_runs"] = concordance(boot, subj, x, y)
        out[arm]["vs_reference"] = score(boot, subj, ref, {arm: x, arm + "'": y}, diffs=[(arm, arm + "'")])
    windows = records(rep)
    kept = [w for w in primary_kept if w in windows]
    if kept:
        subj, ref, (a, b) = window_arrays(kept, oracle, (main, "A"), (main, "B"))
        boot = Bootstrap(subj)
        out["B_vs_A_same_windows"] = {"between_arms": concordance(boot, subj, a, b),
                                      "vs_reference": score(boot, subj, ref, {"A": a, "B": b}, diffs=[("A", "B")])}
    return out


def p90(main, p90_folder, oracle):
    """Arm A with results released at the 90th percentile turnaround against arm A (p50), same windows."""
    kept, excl = paired_set(records(p90_folder, "A"), oracle, (main, "A"), (p90_folder, "A"))
    out = {"exclusions": excl}
    if kept:
        subj, ref, (x, y) = window_arrays(kept, oracle, (main, "A"), (p90_folder, "A"))
        boot = Bootstrap(subj)
        out["between_runs"] = concordance(boot, subj, x, y)
        out["vs_reference"] = score(boot, subj, ref, {"A": x, "A p90": y}, diffs=[("A", "A p90")])
    return out


def oracle_pair(first, second, name):
    """A second Oracle run (retest, or a second model) against the first on the second run's windows."""
    reasons, kept = Counter(), []
    for w in sorted(second["windows"]):
        l1, l2 = first["labels"].get(w), second["labels"].get(w)
        if l1 not in CLASSES + (INSUFFICIENT,) or l2 not in CLASSES + (INSUFFICIENT,):
            reasons["no_label_in_one_run"] += 1
        elif INSUFFICIENT in (l1, l2):
            reasons["insufficient_data_in_one_run"] += 1
        else:
            kept.append(w)
    out = {"first_run": first["name"], "second_run": second["name"], "windows": len(second["windows"]),
           "excluded": dict(sorted(reasons.items())), "analysed": len(kept)}
    if kept:
        subj = np.array([second["subject"][s] for s, _ in kept], dtype=int)
        x, y = codes([first["labels"][w] for w in kept]), codes([second["labels"][w] for w in kept])
        boot = Bootstrap(subj)
        out["between_runs"] = concordance(boot, subj, x, y)
        # the noise of the reference (3.6): the second run's balanced accuracy against the first run's labels
        out["vs_first_run"] = score(boot, subj, x, {name: y})
        out["prevalence_second_run"] = proportion(boot, subj, y == DET, np.ones(len(y)))
    return out


def lightgbm_all_windows(oracle, lgbm):
    """LightGBM alone on every window of the Oracle set with a reading and one of the three reference classes."""
    kept = sorted(w for w in oracle["windows"] if oracle["labels"].get(w) in CLASSES and w in lgbm["p"])
    out = {"windows": len(kept), "without_reading": len([w for w in oracle["windows"] if w not in lgbm["p"]])}
    if kept:
        subj = np.array([oracle["subject"][s] for s, _ in kept], dtype=int)
        ref = codes([oracle["labels"][w] for w in kept])
        boot = Bootstrap(subj)
        out.update(auc(boot, subj, ref, np.array([lgbm["p"][w] for w in kept])))
        out["call"] = score(boot, subj, ref, {"LightGBM": codes([lgbm["call"][w] for w in kept])})
        out["rule"] = rule_verdict(out["auroc"]["value"])
    return out


# ---- checks -----------------------------------------------------------------------------------------------------
def checks(models, oracle, lgbm):
    """Consistency checks; each non-zero count is a warning in the summary."""
    warn = []
    for name, folders in models.items():
        main = folders["main"]
        for role, f in folders.items():
            if role != "main" and (f["model"], f["prompt"]) != (main["model"], main["prompt"]):
                warn.append(f"{name}/{role}: model or prompt differs from main ({f['model']}, {f['prompt']} vs "
                            f"{main['model']}, {main['prompt']})")
            want = "p90" if role == "p90" else "p50"
            if any(want not in a for a in f["availability"]):
                warn.append(f"{name}/{role}: availability rule does not name {want}: {f['availability']}")
            for note, n in f["notes"].items():
                warn.append(f"{name}/{role}: {n} {note}")
            mism = sum(r["oracle_case_label"] is not None and r["oracle_case_label"] != oracle["labels"].get((s, t))
                       for (s, t, _), r in f["runs"].items())
            if mism:
                warn.append(f"{name}/{role}: {mism} case files carry a reference label other than the Oracle set's "
                            "(the Oracle set is used)")
            subj = sum(r["subject"] is not None and oracle["subject"].get(s) not in (None, r["subject"])
                       for (s, _, _), r in f["runs"].items())
            if subj:
                warn.append(f"{name}/{role}: {subj} case files with a subject id other than the Oracle manifest's")
            b_runs = [((s, t), r) for (s, t, a), r in f["runs"].items() if a == "B"]
            logged = [(w, r) for w, r in b_runs if r["logged_call"] is not None]
            off = sum(w not in lgbm["p"] or r["logged_call"] != lgbm["call"][w] or
                      r["logged_p"] is None or abs(r["logged_p"] - lgbm["p"][w]) > P_TOLERANCE for w, r in logged)
            if off:
                warn.append(f"{name}/{role}: {off} of {len(logged)} arm-B readings differ from the LightGBM table")
            if b_runs and str(f["prompt"]).startswith("status-v22"):
                missing = sum(not r["handoff_reading"] for _, r in b_runs)
                if missing:
                    warn.append(f"{name}/{role}: {missing} arm-B runs without the reading in the handover")
    for note, n in oracle["notes"].items():
        warn.append(f"Oracle set: {n} {note}")
    return warn


def completeness(models, oracle, retest):
    """With --unseal: every Oracle-set window must have a record (case or failure) in both arms of each main folder,
    and every retest window in both arms of each repeat folder."""
    gaps = []
    for name, folders in models.items():
        for arm in "AB":
            n = len(oracle["windows"] - records(folders["main"], arm))
            if n:
                gaps.append(f"{name}/main arm {arm}: {n} Oracle-set windows without a run record")
            if folders.get("repeat") and retest:
                n = len(retest["windows"] - records(folders["repeat"], arm))
                if n:
                    gaps.append(f"{name}/repeat arm {arm}: {n} retest windows without a run record")
    return gaps


# ---- output -----------------------------------------------------------------------------------------------------
def flatten(d, path=(), n=(None, None)):
    """Every estimate {value, ci_low, ci_high} in the nested results as one row."""
    if isinstance(d, dict):
        n = (d.get("n_windows", n[0]), d.get("n_patients", n[1]))
        if {"value", "ci_low", "ci_high"} <= set(d):
            yield {"path": "/".join(path), "value": d["value"], "ci_low": d["ci_low"], "ci_high": d["ci_high"],
                   "boot_undefined": d["boot_undefined"], "numerator": d.get("numerator"),
                   "denominator": d.get("denominator"), "n_windows": n[0], "n_patients": n[1]}
            return
        for k, v in d.items():
            yield from flatten(v, path + (str(k),), n)
    elif isinstance(d, list):
        for i, v in enumerate(d):
            key = (v.get("bin") or v.get("tool") or v.get("reference") or v.get("stratum") or str(i)
                   if isinstance(v, dict) else str(i))
            yield from flatten(v, path + (str(key),), n)


def fmt(e, kind="pct", signed=False):
    if not e or e.get("value") is None:
        return "n/a"
    v, lo, hi = e["value"], e["ci_low"], e["ci_high"]
    if kind == "pct":
        s = f"{100 * v:+.1f}" if signed else f"{100 * v:.1f}"
        ci = f"[{100 * lo:+.1f}, {100 * hi:+.1f}]" if signed else f"[{100 * lo:.1f}, {100 * hi:.1f}]"
        return f"{s}{' pts' if signed else ' %'} {ci if lo is not None else '[n/a]'}"
    s = f"{v:+.3f}" if signed else f"{v:.3f}"
    return f"{s} [{lo:.3f}, {hi:.3f}]" if lo is not None else f"{s} [n/a]"


def summary(res):
    L = []
    s = res["settings"]
    L.append("B.Sc. official analysis (thesis 3.6), aggregates only" + ("" if s["unsealed"] else
                                                                       " - VALIDATION / sealed mode, not results"))
    L.append(f"  bootstrap: patient level, {N_BOOT:,} resamples, seed {BOOTSTRAP_SEED}, 95 % percentile CIs; "
             f"commit {str(s['git']['head'])[:10]} ({'script committed' if s['git']['script_committed'] else 'script NOT committed'})")
    L.append(f"  Oracle set {s['oracle_set']}; LightGBM {Path(s['lgbm_run']).name}, RQ3 bins {s['rq3_edges']}")
    for name, m in res["models"].items():
        L.append("")
        L.append(f"== {name}{' (primary)' if m['primary_model'] else ' (secondary)'}: {m['model']}, {m['prompt']}")
        ex = m["exclusions"]
        L.append(f"  windows with a run record {ex['windows_with_a_record']}; Oracle-set windows without a record: "
                 f"A {ex['oracle_set_windows_without_a_record']['A']}, B {ex['oracle_set_windows_without_a_record']['B']}")
        L.append("  excluded (first reason): " + ", ".join(f"{k.replace('_', ' ')} {v}"
                                                         for k, v in ex["excluded_by_first_reason"].items()))
        L.append(f"  run states A {ex['run_states']['first']}, B {ex['run_states']['second']}")
        if "analysis_set" not in m:
            L.append("  nothing to analyse")
            continue
        a_set, arms = m["analysis_set"], m["arms"]
        L.append(f"  analysis set: {a_set['windows']} windows, {a_set['patients']} patients, {a_set['deteriorating']} "
                 f"deteriorating (prevalence {fmt(arms['prevalence'])}); windows per patient {a_set['windows_per_patient']}")
        pe = m["primary_endpoint"]
        L.append(f"  PRIMARY balanced accuracy: A {fmt(pe['A'])}, B {fmt(pe['B'])}; B - A "
                 f"{fmt(pe['balanced_accuracy_B_minus_A'], signed=True)}")
        L.append(f"     its parts B - A: sensitivity {fmt(pe['sensitivity_B_minus_A'], signed=True)}, specificity "
                 f"{fmt(pe['specificity_B_minus_A'], signed=True)}")
        L.append("  secondary (A | B | B - A):")
        for k in ("sensitivity", "specificity", "agreement_binary", "agreement_3class", "precision", "f1"):
            r = arms["readers"]
            L.append(f"     {k:18s} {fmt(r['A'][k])} | {fmt(r['B'][k])} | {fmt(arms['differences']['B - A'][k], signed=True)}")
        for k in ("kappa_binary", "kappa_3class"):
            r = arms["readers"]
            L.append(f"     {k:18s} {fmt(r['A'][k], 'num')} | {fmt(r['B'][k], 'num')} | "
                     f"{fmt(arms['differences']['B - A'][k], 'num', signed=True)}")
        for row in m["discordance"]["by_binary_reference"]:
            L.append(f"  McNemar (check), Oracle {row['reference']} ({row['windows']}): only A right {row['only_A_right']},"
                     f" only B right {row['only_B_right']}, exact p = {row['mcnemar_exact_p']:.3f}")
        lg, r = m["lightgbm_alone"], arms["readers"]["LightGBM"]
        L.append(f"  LightGBM alone: AUROC {fmt(lg['auroc'], 'num')}, AUPRC {fmt(lg['auprc'], 'num')}; call: balanced "
                 f"accuracy {fmt(r['balanced_accuracy'])}, agreement {fmt(r['agreement_binary'])}")
        L.append(f"     B - LightGBM balanced accuracy {fmt(arms['differences']['B - LightGBM']['balanced_accuracy'], signed=True)}")
        L.append(f"     0.83 rule: {lg['rule']}")
        q = m["rq3"]
        rv = q["review"]["tool_calls_per_run"]
        L.append(f"  RQ3 review: tool calls per run A {fmt(rv['A'], 'num')}, B {fmt(rv['B'], 'num')}, B - A "
                 f"{fmt(rv['B - A'], 'num', signed=True)}")
        dfr = q["deference"]["binary"]
        for k in ("model_right", "model_wrong"):
            e = dfr[f"B_gives_model_answer_{k}"]
            L.append(f"  RQ3 deference (binary), {k.replace('_', ' ')}: B gives the model's answer in "
                     f"{e['numerator']:.0f}/{e['denominator']:.0f} = {fmt(e)}")
        for row in q["bins"]:
            L.append(f"  RQ3 bin {row['bin']:6s} ({row['limits']}): {row['windows']} windows, {row['deteriorating']} "
                     f"deteriorating; agreement A {fmt(row['agreement_binary_A'])}, B {fmt(row['agreement_binary_B'])}, "
                     f"B - A {fmt(row['agreement_binary_B_minus_A'], signed=True)}")
        for row in q.get("by_domain", []):
            if row["mode"] != "only":
                if row.get("estimated", True):
                    L.append(f"  RQ3 domain {row['stratum']:24s}: {row['windows']:3d} deteriorating windows; recall A "
                             f"{fmt(row['recall_A'])}, B {fmt(row['recall_B'])}, B - A "
                             f"{fmt(row['recall_B_minus_A'], signed=True)}; model {fmt(row['recall_LightGBM'])}")
                else:
                    L.append(f"  RQ3 domain {row['stratum']:24s}: {row['windows']:3d} deteriorating windows (< "
                             f"{MIN_STRATUM_WINDOWS}: counts only); recognised A {row['recognised_A']}, B "
                             f"{row['recognised_B']}, model {row['recognised_LightGBM']}; only A {row['only_A_recognised']}, "
                             f"only B {row['only_B_recognised']}")
        if "repeat" in m:
            for arm in ("A", "B"):
                rr = m["repeat"].get(arm, {})
                if "between_runs" in rr:
                    br, vr = rr["between_runs"], rr["vs_reference"]
                    L.append(f"  repeat {arm} vs {arm}' ({br['n_windows']} windows): agreement binary "
                             f"{fmt(br['agreement_binary'])}, kappa binary {fmt(br['kappa_binary'], 'num')}, 3-class kappa "
                             f"{fmt(br['kappa_3class'], 'num')}; balanced accuracy {arm}' - {arm} "
                             f"{fmt(vr['differences'][arm + chr(39) + ' - ' + arm]['balanced_accuracy'], signed=True)}")
            same = m["repeat"].get("B_vs_A_same_windows")
            if same:
                L.append(f"  B - A on the repeat windows ({same['vs_reference']['n_windows']}): balanced accuracy "
                         f"{fmt(same['vs_reference']['differences']['B - A']['balanced_accuracy'], signed=True)}")
        if m.get("p90", {}).get("vs_reference"):
            pv = m["p90"]
            L.append(f"  p90 ({pv['vs_reference']['n_windows']} windows): balanced accuracy A p90 - A "
                     f"{fmt(pv['vs_reference']['differences']['A p90 - A']['balanced_accuracy'], signed=True)}; "
                     f"agreement A vs A p90 binary {fmt(pv['between_runs']['agreement_binary'])}, 3-class "
                     f"{fmt(pv['between_runs']['agreement_3class'])}")
    la = res.get("lightgbm_all_windows")
    if la and la.get("windows"):
        L.append("")
        L.append(f"LightGBM alone on all {la['windows']} Oracle-set windows with a valid label: AUROC "
                 f"{fmt(la['auroc'], 'num')}, AUPRC {fmt(la['auprc'], 'num')} ({la['rule']})")
    for key in ("oracle_retest", "oracle_second"):
        o = res.get(key)
        if o and o.get("between_runs"):
            br = o["between_runs"]
            who = list(o["vs_first_run"]["readers"])[0]
            L.append(f"{key.replace('_', ' ').capitalize()} ({o['second_run']} vs {o['first_run']}, {o['analysed']} "
                     f"windows, excluded {o['excluded']}): agreement binary {fmt(br['agreement_binary'])}, 3-class "
                     f"{fmt(br['agreement_3class'])}; kappa binary {fmt(br['kappa_binary'], 'num')}, 3-class "
                     f"{fmt(br['kappa_3class'], 'num')}; balanced accuracy against the first run "
                     f"{fmt(o['vs_first_run']['readers'][who]['balanced_accuracy'])}")
    L.append("")
    L.append("Checks: " + ("none raised" if not res["warnings"] else f"{len(res['warnings'])} warning(s)"))
    L += [f"  ! {w}" for w in res["warnings"]]
    return "\n".join(L) + "\n"


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return float(x) if math.isfinite(x) else None
    return x


def git_info():
    def git(*a):
        r = subprocess.run(["git", *a], cwd=REPO, capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else None
    script = Path(__file__).resolve().relative_to(REPO)
    return {"head": git("rev-parse", "HEAD"), "tag": git("describe", "--tags", "--exact-match", "HEAD"),
            "script": str(script), "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "script_committed": git("ls-files", str(script)) == str(script)
            and git("status", "--porcelain", "--", str(script)) == ""}


def write(res, out):
    out.mkdir(parents=True, exist_ok=True)
    (out / "analysis.json").write_text(json.dumps(jsonable(res), indent=1) + "\n")
    rows = []
    for name, m in res["models"].items():
        rows += [{"model": name, **r} for r in flatten(m)]
    for key in ("lightgbm_all_windows", "oracle_retest", "oracle_second"):
        if res.get(key):
            rows += [{"model": key, **r} for r in flatten(res[key])]
    pd.DataFrame(rows).to_csv(out / "estimates.csv", index=False)
    ex, dis, conf, bins, tools, doms = [], [], [], [], [], []
    for name, m in res["models"].items():
        for analysis, e in [("main", m["exclusions"])] + \
                [(f"repeat_{a}", m.get("repeat", {}).get(a, {}).get("exclusions")) for a in "AB"] + \
                [("p90", m.get("p90", {}).get("exclusions"))]:
            if e:
                ex.append({"model": name, "analysis": analysis, "windows_with_a_record": e["windows_with_a_record"],
                           **e["excluded_by_first_reason"], "analysed": e["analysed"]})
        if "discordance" not in m:
            continue
        dis += [{"model": name, **r} for r in m["discordance"]["by_binary_reference"]]
        for reader, c in m["confusion"].items():
            conf += [{"model": name, "reader": reader, "reference": r[len("reference_"):],
                      **{k[len("answer_"):]: v for k, v in cols.items()}} for r, cols in c.items()]
        for row in m["rq3"]["bins"]:
            flat = {k: v for k, v in row.items() if not isinstance(v, dict)}
            for k, v in row.items():
                if isinstance(v, dict):
                    flat.update({k: v["value"], f"{k}_ci_low": v["ci_low"], f"{k}_ci_high": v["ci_high"]})
            bins.append({"model": name, **flat})
        for row in m["rq3"].get("by_domain", []):
            flat = {k: v for k, v in row.items() if not isinstance(v, dict)}
            for k, v in row.items():
                if isinstance(v, dict):
                    flat.update({k: v["value"], f"{k}_ci_low": v["ci_low"], f"{k}_ci_high": v["ci_high"]})
            doms.append({"model": name, **flat})
        for arm, rows_ in m["tool_reading"].items():
            for r in rows_:
                tools.append({"model": name, "arm": arm, "tool": r["tool"],
                              "share_of_runs": r["share_of_runs"]["value"], "share_ci_low": r["share_of_runs"]["ci_low"],
                              "share_ci_high": r["share_of_runs"]["ci_high"], "misses": r["misses"],
                              "misses_called": r["misses_called"], "hits": r["hits"], "hits_called": r["hits_called"],
                              "misses_minus_hits": r["share_misses_minus_hits"]["value"],
                              "mmh_ci_low": r["share_misses_minus_hits"]["ci_low"],
                              "mmh_ci_high": r["share_misses_minus_hits"]["ci_high"]})
    pd.DataFrame(ex).convert_dtypes().to_csv(out / "exclusions.csv", index=False)
    for fname, data in (("discordance", dis), ("confusion", conf), ("rq3_bins", bins), ("tool_reading", tools),
                        ("rq3_domains", doms)):
        pd.DataFrame(data).to_csv(out / f"{fname}.csv", index=False)
    (out / "summary.txt").write_text(res["summary"])


# ---- main -------------------------------------------------------------------------------------------------------
def parse_runs(specs):
    models = {}
    for spec in specs:
        m = re.fullmatch(r"([^:=]+):([^:=]+)=(.+)", spec)
        if not m or m.group(2) not in ROLES:
            raise SystemExit(f"--run {spec!r}: expected MODEL:ROLE=FOLDER with ROLE in {ROLES}")
        name, role, folder = m.groups()
        if role in models.setdefault(name, {}):
            raise SystemExit(f"--run: {name}:{role} given twice")
        models[name][role] = resolve(folder, OUTPUTS)
    for name, roles in models.items():
        if "main" not in roles:
            raise SystemExit(f"--run: model {name} has no main folder")
    return models


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", metavar="MODEL:ROLE=FOLDER",
                    help="agent outputs per model and role (main, repeat, p90); the first model is the primary one")
    ap.add_argument("--oracle-set", default=DEFAULT_ORACLE)
    ap.add_argument("--oracle-retest", default=DEFAULT_RETEST, help="'none' to skip")
    ap.add_argument("--oracle-retest-of", default=None, help="default: --oracle-set")
    ap.add_argument("--oracle-second", default=None, help="optional second Oracle model on the retest windows")
    ap.add_argument("--lgbm-run", default=DEFAULT_LGBM)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--unseal", action="store_true", help="the one real run on the test set, after the last agent run")
    ap.add_argument("--allow-incomplete", action="store_true",
                    help="with --unseal: analyse although runs are missing (a deviation, list it)")
    args = ap.parse_args(argv)

    specs = parse_runs(args.run or DEFAULT_RUNS)
    oracle_path = resolve(args.oracle_set, ORACLE_RUNS)
    retest_path = None if str(args.oracle_retest).lower() == "none" else resolve(args.oracle_retest, ORACLE_RUNS)
    retest_of_path = resolve(args.oracle_retest_of, ORACLE_RUNS) if args.oracle_retest_of else oracle_path
    second_path = resolve(args.oracle_second, ORACLE_RUNS) if args.oracle_second else None
    # every input is checked against the seal before any file is opened
    for name, roles in specs.items():
        for role, path in roles.items():
            guard(path, f"agent outputs {name}:{role}", args.unseal)
    for what, path in (("Oracle set", oracle_path), ("Oracle retest", retest_path),
                       ("Oracle retest's first run", retest_of_path), ("second Oracle model", second_path)):
        if path is not None:
            guard(path, what, args.unseal)

    models, skipped = {}, []
    for name, roles in specs.items():
        loaded = {}
        for role, path in roles.items():
            f = load_agent_folder(path, role, args.unseal)
            if f is None:
                if role == "main":
                    raise SystemExit(f"{name}: main folder {path} does not exist")
                skipped.append(f"{name}:{role} ({path.name}: not there, skipped)")
            else:
                loaded[role] = f
        models[name] = loaded
    oracle = load_oracle_set(oracle_path, args.unseal, "Oracle set")
    retest = load_oracle_set(retest_path, args.unseal, "Oracle retest") \
        if retest_path is not None and retest_path.is_dir() else None
    if retest_path is not None and retest is None:
        skipped.append(f"Oracle retest ({retest_path.name}: not there, skipped)")
    retest_of = oracle if retest_of_path == oracle_path else load_oracle_set(retest_of_path, args.unseal,
                                                                            "Oracle retest's first run")
    second = load_oracle_set(second_path, args.unseal, "second Oracle model") if second_path is not None else None
    lgbm = load_lgbm(resolve(args.lgbm_run, REPO))

    if args.unseal and not args.allow_incomplete:
        gaps = completeness(models, oracle, retest)
        if gaps:
            raise SystemExit("REFUSED: runs are missing, and no agent result is analysed before the last run "
                             "(3.6):\n  " + "\n  ".join(gaps) + "\n(--allow-incomplete overrides; list it as a deviation)")

    primary = next(iter(models))
    res = {"settings": {
        "unsealed": args.unseal, "bootstrap_seed": BOOTSTRAP_SEED, "n_boot": N_BOOT, "ci_percentiles": CI_PERCENTILES,
        "auroc_rule": AUROC_RULE, "primary_model": primary, "oracle_set": oracle["name"],
        "oracle_retest": retest["name"] if retest else None, "oracle_retest_of": retest_of["name"],
        "oracle_second": second["name"] if second else None, "lgbm_run": lgbm["path"].replace(str(REPO) + "/", ""),
        "rq3_edges": lgbm["edges"], "rq3_rule": lgbm["edges_rule"],
        "inputs": {n: {r: f["name"] for r, f in fs.items()} for n, fs in models.items()}, "skipped": skipped,
        "git": git_info(), "python": sys.version.split()[0],
        "versions": {"numpy": np.__version__, "pandas": pd.__version__}}}
    res["models"] = {name: analyse_model(name, folders, oracle, lgbm, name == primary)
                     for name, folders in models.items()}
    res["lightgbm_all_windows"] = lightgbm_all_windows(oracle, lgbm)
    res["oracle_retest"] = oracle_pair(retest_of, retest, "retest") if retest else None
    res["oracle_second"] = oracle_pair(retest_of, second, "second model") if second else None
    res["warnings"] = checks(models, oracle, lgbm) + [f"skipped: {s}" for s in skipped]
    pm, la = res["models"][primary], res["lightgbm_all_windows"]
    if pm.get("lightgbm_alone") and la.get("auroc") and None not in (pm["lightgbm_alone"]["auroc"]["value"],
                                                                     la["auroc"]["value"]):
        if (pm["lightgbm_alone"]["auroc"]["value"] >= AUROC_RULE) != (la["auroc"]["value"] >= AUROC_RULE):
            res["warnings"].append("the 0.83 rule falls on different sides on the primary analysis set and on all "
                                   "valid windows; the verdict uses the analysis set")
    res["summary"] = summary(res)
    write(res, resolve(args.out, REPO))
    print(res["summary"], end="")
    return res


if __name__ == "__main__":
    main()
