"""The ML model as a tool - the evaluation's arm B (tool name ``DeteriorationModel``).

The tool was called ``VitalsModel`` until status-v16; renamed in status-v17 (2026-11-27),
because it read labs and medication too. Since 2026-12-07 it reads neither (against behaviour
imitation): the bedside monitor and its ECG analysis, the charted temperature, oxygen and ventilator values and the
vasopressor dose. The module keeps its old name for its imports.

Arm A is the agent (or the physician) with the eight reading tools; arm B adds
this one. It returns the Oracle-trained LightGBM's reading of the half hour that
has just ended: probabilities for improving / stable / deteriorating, its call and
the signals that moved it most, summed per signal from the model's SHAP values.

Where the numbers come from: one fixed table, the official model's
(``lightgbm_deterioration_model/runs/lgbm_official_v2/``, written by
``LightGBM_Deterioration_Model.ipynb`` from the v9 Oracle labels; ``lgbm_official_v1`` until 2026-12-05, from the v7
labels; file names kept from the leave-one-patient-out tables). Since
2026-12-03 (as the Oracle has one fixed configuration) there is no
environment variable to point the tool elsewhere: until then ``MIRA_VITALS_MODEL`` chose the table and,
unset, fell back silently to the development model A3 (``runs/lgbm_overall_a3/``). The table holds
predictions for validation and test windows only, made by a model trained on the training patients;
anywhere else the tool says it has nothing. run_mimic stops an arm-B run before it starts if the table
is missing.

The edge minute and second (fixed 2026-09-29 and 2026-10-14): the features at a window end stop at
minute t-1, and a monitor sample is filed under the minute it was taken in, so nothing after the
window's edge reaches the model (``agent-vs-ml-input-parity``).
"""

from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path
from typing import Optional

ICU_GOLD = Path(__file__).resolve().parents[2] / "oracle"
#: The LightGBM deterioration model's outputs (oracle/runs until 2026-11-25).
LGBM_RUNS = Path(__file__).resolve().parents[2] / "lightgbm_deterioration_model" / "runs"
#: The official model's predictions - the only table the tool reads (no override, 2026-12-03).
PREDICTIONS = LGBM_RUNS / "lgbm_official_v2" / "loso_predictions.parquet"
#: What a table without a model card is: the monitor-only A0 the tool started with.
A0_CARD = {"name": "Vitals model", "inputs": "the bedside monitor and the charted vital signs"}
#: The model's blind spot, stated in the trust line (2026-12-07; extended the same evening to the
#: renal and metabolic state, once the model read no laboratory values). Measured in
#: lightgbm_deterioration_model/LightGBM_Ablations.ipynb, section 7: out of fold on the 999 training patients of the
#: model of record (its configuration, three fold draws), against all not deteriorating windows, the deteriorating
#: windows in which the Oracle (v9, deteriorating_domains) found only one system worse: only neurological, 30 windows,
#: AUROC 0.539 [0.449, 0.612]; only renal and metabolic, 14 windows, AUROC 0.487 [0.291, 0.682]. The model has no
#: neurological input and no laboratory values. Keyed by the hyperparameter study in the model card, so a model that
#: was not measured states nothing (the 1,096-input model of study official_v2_999train, with labs and drug classes,
#: had its own entry: neurological only, AUROC 0.47).
BLIND_SPOT = {"official_v2_999train_no_labs_meds": (
    "It reads no neurological findings (no GCS, sedation or delirium scores) and no laboratory values: where only "
    "the neurological state or only the renal and metabolic state worsened, it did no better than chance (AUROC 0.54 "
    "and 0.49 in cross-validation on its training patients).")}
#: How many signals the reading lists.
TOP = 4
#: The three blocks of the reading after its identity line, in the order render prints them (PLAN_ABLATION.md 2.1):
#: "reading" = the probabilities, the call and the calls of the half hours before; "explanation" = what moved it most
#: (the SHAP heading and its signal lines); "trust" = how far to trust it. The official arm B shows all three.
PARTS = ("reading", "explanation", "trust")
#: Post hoc rerun (2026-12-18): the call-rule sentence of call_rule_text,
#: decided on 2026-12-07 and shown in none of the official readings, because the result's model entry lacks the card's
#: call rule and class weights (PLAN_ABLATION.md 11.6). A part only arm S names: it is not in PARTS, so the default
#: text, and with it arm B and every arm of the official runs and the ablation, stays the same byte for byte
#: (tools/ablation_text_check.py).
CALL_RULE = "call_rule"
_WORD = {"det": "deteriorating", "stable": "stable", "imp": "improving"}


@lru_cache(maxsize=1)
def _tables():
    import pandas as pd

    if not PREDICTIONS.exists():
        return None, None, {}
    predictions = pd.read_parquet(PREDICTIONS)
    predictions = predictions[predictions["domain"] == "overall"]
    shap_path = PREDICTIONS.with_name("loso_shap.parquet")
    shap = pd.read_parquet(shap_path) if shap_path.exists() else None
    if shap is not None:
        shap = shap[shap["domain"] == "overall"]
    scores = {}
    scores_path = PREDICTIONS.with_name("loso_scores.csv")
    if scores_path.exists():
        frame = pd.read_csv(scores_path)
        row = frame[(frame["model"] == "LightGBM") & (frame["cohort"] == "all")]
        if len(row):
            scores = {k: row.iloc[0][k] for k in ("patients", "det_auroc_within", "det_patients",
                                                  "det_auroc_pooled", "det_auprc", "det_prevalence",
                                                  "imp_auroc_pooled", "imp_auroc_within", "measured_on")
                      if k in row}
    return predictions, shap, scores


def call_rule_text(model: dict) -> str:
    """Why the call can differ from the probabilities shown (2026-12-07, after a fresh review): the call is the
    class the model scores highest before calibration, trained with the deteriorating half hours weighted higher, and
    the probabilities are calibrated. In 29 of the 300 agent test windows the call was deteriorating while the
    probabilities shown made another class more likely (lowest probability of deteriorating among those calls 0.26;
    with the 1,096-input model until 2026-12-07: 31, 0.27).
    Empty for a model whose card states no weighted call rule."""
    weights = model.get("class_weights") or {}
    if "weighted" not in str(model.get("call_rule") or "") or not weights.get("deteriorating"):
        return ""
    others = [w for k, w in weights.items() if k != "deteriorating" and w]
    if not others:
        return ""
    low, high = weights["deteriorating"] / max(others), weights["deteriorating"] / min(others)
    times = "about twice" if 1.8 <= low and high <= 2.3 else f"{low:.1f} to {high:.1f} times"
    return (f" The call is the class it scores highest before calibration: it was trained with the deteriorating half "
            f"hours weighted {times} as high as the others, so it may call deteriorating where the probabilities "
            f"above make another class more likely.")


@lru_cache(maxsize=1)
def card() -> dict:
    """Name and inputs of the model behind the table, as the reading states them."""
    path = PREDICTIONS.with_name("model_card.json")
    return {**A0_CARD, **json.loads(path.read_text())} if path.exists() else dict(A0_CARD)


@lru_cache(maxsize=None)
def _keys_for_stay(icustay_id: int) -> tuple:
    """Every ``run/alias`` under which oracle holds this stay."""
    keys = []
    for manifest in sorted((ICU_GOLD / "runs").glob("*/manifest.json")):
        try:
            patients = json.loads(manifest.read_text()).get("patients", [])
        except (OSError, json.JSONDecodeError):
            continue
        keys += [f"{manifest.parent.name}/{p['alias']}" for p in patients
                 if p.get("icustay_id") == icustay_id]
    return tuple(keys)


def assessment(icustay_id: int, cutoff: int) -> Optional[dict]:
    """The model's reading of the half hour ending at ``cutoff``, or None."""
    predictions, shap, scores = _tables()
    if predictions is None:
        return None
    keys = set(_keys_for_stay(int(icustay_id)))
    rows = predictions[predictions["alias"].isin(keys) & (predictions["end_min"] == int(cutoff))]
    if rows.empty:
        return None
    row = rows.iloc[0]
    # A binary model (LightGBM_Tool_Clean_Split.ipynb) has only P(deteriorating); a card threshold,
    # fixed on validation, decides the leaning instead of the argmax.
    threshold = card().get("threshold")
    binary = row["p_stable"] != row["p_stable"]
    p = {"det": float(row["p_det"])} if binary else \
        {"det": float(row["p_det"]), "stable": float(row["p_stable"]), "imp": float(row["p_imp"])}
    if "call" in row.index and row["call"] == row["call"]:
        leaning = str(row["call"])          # the model's own call, stored with the table (variant D, 2026-12-02)
    elif threshold is not None and p["det"] >= threshold:
        leaning = "deteriorating"
    elif binary:
        leaning = "not deteriorating"
    else:
        rest = p if threshold is None else {k: v for k, v in p.items() if k != "det"}
        leaning = _WORD[max(rest, key=rest.get)]
    out = {"window_end_min": int(cutoff), "window_start_min": int(cutoff) - 30,
           "p": {k: round(v, 3) for k, v in p.items()}, "threshold": threshold,
           "leaning": leaning, "signals": [],
           # Variant D (2026-12-02): the agent reads the model's call and its calls for the three half hours
           # before, where the table stores a call; a table without one keeps the probabilities-only text.
           "call": leaning if "call" in row.index else None,
           "history": _history(predictions, keys, int(cutoff)) if "call" in row.index else [],
           "model": {"source": str(PREDICTIONS), "name": card()["name"], "inputs": card()["inputs"],
                     # 2026-12-02: the calibration sentence of the trust line needs this; before, only the preview
                     # (Tool_Output_Variants.ipynb) set it, so the real tool never said what the calibration means.
                     "calibrated": bool(card().get("calibrated")),
                     "measured_on": scores.get("measured_on"),
                     "patients": _int(scores.get("patients")),
                     # 2026-12-02: the trust line quotes the pooled AUROC and the AUPRC beside the
                     # prevalence; the within-patient AUROC rests on too few patients and left the thesis.
                     "pooled_auroc": _round(scores.get("det_auroc_pooled")),
                     "auprc": _round(scores.get("det_auprc")),
                     "prevalence": _round(scores.get("det_prevalence")),
                     "improving_auroc": _round(scores.get("imp_auroc_pooled")),
                     "within_patient_auroc": _round(scores.get("det_auroc_within")),
                     "within_patient_n": _int(scores.get("det_patients")),
                     "improving_within_auroc": _round(scores.get("imp_auroc_within"))}}
    if shap is not None:
        mine = shap[(shap["alias"] == row["alias"]) & (shap["end_min"] == int(cutoff))]
        if len(mine):
            sys.path.insert(0, str(ICU_GOLD / "src"))
            from icu_gold.ml_runs import humanise

            top = mine.assign(_abs=mine["contribution"].abs()).sort_values(
                "_abs", ascending=False).head(TOP)
            out["signals"] = [_signal(r, humanise) for r in top.itertuples()]
    return out


def _history(predictions, keys, cutoff: int, n: int = 3) -> list:
    """The model's calls for the n half hours before this one, oldest first; "no reading" where it has none."""
    out = []
    for end in range(cutoff - 30 * n, cutoff, 30):
        if end <= 0:
            continue
        rows = predictions[predictions["alias"].isin(keys) & (predictions["end_min"] == end)]
        call = str(rows.iloc[0]["call"]) if len(rows) and rows.iloc[0]["call"] == rows.iloc[0]["call"] else None
        out.append({"window": f"{_clock(end - 30)}-{_clock(end)}", "call": call or "no reading"})
    return out


def _signal(r, humanise) -> dict:
    from icu_gold.ml_runs import describe
    value = None if r.top_value != r.top_value else round(float(r.top_value), 1)
    feature = humanise(r.top_feature)
    if r.top_feature.startswith("med_"):      # a yes/no flag reads as one, not as 1.0
        feature, value = f"{feature}: {'yes' if value else 'no'}", None
    return {"signal": r.signal, "contribution": round(float(r.contribution), 2),
            "feature": feature, "value": value,
            # the feature and its value in plain words with units (2026-12-02)
            "part": describe(r.top_feature, None if r.top_value != r.top_value else float(r.top_value))}


def _int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _round(value):
    try:
        return round(float(value), 2)
    except (TypeError, ValueError):
        return None


def _clock(minutes: int) -> str:
    return f"{minutes // 60}:{minutes % 60:02d}"


def render(result: Optional[dict], cutoff: int, parts: tuple = PARTS) -> str:
    """What the agent reads, and the physician sees, in arm B.

    ``parts`` (post hoc ablation, PLAN_ABLATION.md section 8, 2026-12-11): which of the blocks in :data:`PARTS` are
    printed after the identity line, which is always printed. The default prints all three and is the text of the
    official runs, byte for byte (tools/ablation_text_check.py); a block left out takes the blank line before it along.
    No block is reworded. :data:`CALL_RULE` among the parts (arm S, post hoc rerun 2026-12-18) adds the call-rule
    sentence after the call line and nothing else.
    """
    unknown = [part for part in parts if part not in PARTS and part != CALL_RULE]
    if unknown:
        raise ValueError(f"reading parts {unknown}: use some of {PARTS} and {CALL_RULE!r}")
    window = f"{_clock(cutoff - 30)}-{_clock(cutoff)} after ICU admission"
    if not result:
        return (f"**{card()['name']}**\n\nNo reading for the half hour "
                f"{window}. The model scores only half hours in its table - "
                "ones the bedside monitor recorded for at least 15 of the 30 minutes.")
    p = result["p"]
    model = result["model"]
    lines = [
        f"**{model.get('name', A0_CARD['name'])}** (a LightGBM on "
        f"{model.get('inputs', A0_CARD['inputs'])}, up to this moment; it never saw this patient)",
    ]
    if "reading" in parts:
        lines += [
            "",
            # 2026-11-22 (E1): probabilities only. Since 2026-12-02 (variant D) the call and the calls of the
            # half hours before follow when the table stores a call (result["call"], result["history"]).
            f"Its probabilities for the half hour {window}: "
            + (f"deteriorating {p['det']:.2f}." if "stable" not in p else
               f"deteriorating {p['det']:.2f} · stable {p['stable']:.2f} · improving {p['imp']:.2f}."),
        ]
        if result.get("call"):
            # call_rule_text is empty for the official model's result (PLAN_ABLATION.md 11.6): kept as run. With the
            # part CALL_RULE (arm S, post hoc 2026-12-18) it gets the card's call rule and class weights, as decided
            # on 2026-12-07; the model entry of the result itself is not changed (the run record keeps it as run).
            rule = (call_rule_text({**model, "call_rule": card().get("call_rule"),
                                    "class_weights": card().get("class_weights")})
                    if CALL_RULE in parts else call_rule_text(model))
            lines.append(f"Its call for this half hour: **{result['call']}**." + rule)
        if result.get("history"):
            lines.append("Its calls for the half hours before: "
                         + " · ".join(f"{h['window']} {h['call']}" for h in result["history"]) + ".")
    if result["signals"] and "explanation" in parts:
        # 2026-12-02: plain words, and negative = towards deteriorating (as the labels code it, -1),
        # so the sign is flipped from the SHAP log-odds of deteriorating that the table stores.
        other = "stable" if "stable" in p else "not deteriorating"
        lines += ["", f"What moved it most (SHAP, log-odds of {other} against deteriorating, summed per signal; "
                      f"negative = towards deteriorating, positive = towards {other}):"]
        for s in result["signals"]:
            towards = "deteriorating" if s["contribution"] > 0 else other
            if s.get("part"):
                lines.append(f"- {s['signal']} {-s['contribution']:+.2f}, towards {towards}. "
                             f"Largest part: {s['part']}.")
            else:
                value = f": {s['value']:g}" if s["value"] is not None else ""
                lines.append(f"- {s['signal']} {-s['contribution']:+.2f}, towards {towards} "
                             f"(largest part: {s['feature']}{value})")
    if "trust" not in parts:
        return "\n".join(lines)
    calibrated = (" Its probabilities are calibrated on its training patients: of the half hours to which it "
                  "gives a probability of deteriorating of about 0.30, about 3 in 10 were deteriorating."
                  if model.get("calibrated") else "")
    if model.get("pooled_auroc") is not None:
        # 2026-12-02: pooled AUROC and AUPRC beside the prevalence, measured on patients the model never saw.
        n = model.get("patients")
        where = f"on {n} {model['measured_on']} patients it never saw" if n and model.get("measured_on") \
            else "on patients it never saw"
        trust = (f"How far to trust it: {where}, it ranked the deteriorating half hours above the others with an "
                 f"AUROC of {model['pooled_auroc']:.2f} (0.50 = chance)")
        if model.get("auprc") is not None and model.get("prevalence") is not None:
            trust += (f", and its average precision for deteriorating was {model['auprc']:.2f}, where chance would "
                      f"be {model['prevalence']:.2f}, the share of half hours that were deteriorating")
        trust += "."
        improving = model.get("improving_auroc")
        if "stable" in p and improving is not None:
            trust += (" Its *improving* is barely better than chance." if improving < 0.6 else
                      f" Its *improving* reaches an AUROC of {improving:.2f}.")
        limit = BLIND_SPOT.get(card().get("hyperparameter_search", {}).get("study"))
        if limit:
            trust += " " + limit
        lines += ["", trust + calibrated]
    elif model.get("within_patient_auroc") is not None:      # tables written before 2026-12-02
        improving = model.get("improving_within_auroc")
        where = f"{model['within_patient_n']} {model['measured_on']} patients" if model.get("measured_on") \
            else f"{model['within_patient_n']} patients"
        lines += ["", f"How far to trust it: within a patient it ranks the half hours that "
                      f"were deteriorating above the others {model['within_patient_auroc']:.2f} "
                      f"of the time (AUROC, {where}), and it "
                      "tells a sick patient from a well one better than it times a change."
                      + ("" if "stable" not in p else
                         " Its *improving* is barely better than chance." if improving is None
                         or improving < 0.6 else
                         f" Its *improving* ranks {improving:.2f} within a patient.")
                      + calibrated]
    return "\n".join(lines)
