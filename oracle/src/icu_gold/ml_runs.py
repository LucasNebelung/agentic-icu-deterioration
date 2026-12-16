"""Read the Oracle-trained LightGBM's predictions so the review console can show them.

The default is `Oracle_Overall_LightGBM_all.ipynb`: one LightGBM on the Oracle's
*overall* label (the question the physician is asked), trained on every labelled
patient - the dense runs and the RealICU-sampled round. `Oracle_Domain_LightGBM.ipynb`
(one model per 1A domain, ``--ml-predictions lightgbm_deterioration_model/runs/lgbm_domains_batch23/...``)
reads the same way; the table's ``domain`` column says which. Both train on the
universal EWS feature set (circEWS, ECG, charted vitals, static, clock - the
monitored physiology up to each window's end) against the Oracle's hindsight
labels, and scores every patient with a model that never saw that patient
(leave one patient out). Those out-of-fold predictions are what this reads:
for a patient in the table, the prediction on screen is an honest one.

Two facts from that notebook decide how the console presents it, so they are
carried here rather than left to the page:

* **The argmax is almost always "stable".** Classes are balanced by weight, but
  at eleven patients the ranking is the informative output - within a stay the
  haemodynamic model ranks the Oracle's deteriorating half-hours above the rest
  (within-patient AUROC 0.70). So the probabilities are sent, not only a label.
* **It is a student of the Oracle.** It learnt from hindsight labels, so where
  it agrees with the Oracle that is partly by construction. ``y_true`` is the
  Oracle's own label and is never sent: the hindsight switch shows that, and
  the ML switch must not reveal it through the back door.

Keyed like the notebook keyed it: ``f"{run_dir.name.split('_')[0]}_{alias}"``,
e.g. ``batch3_p04_E_onset``. The prefix matters - ``dense3_v4`` and
``batch2_dense_v4`` both have a ``p01_A_death`` and they are different patients.
"""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path
from typing import Optional

DEFAULT_PREDICTIONS = (Path(__file__).resolve().parents[3]
                       / "lightgbm_deterioration_model/runs/lgbm_overall_all/loso_predictions.parquet")
#: Targets a table may hold: the overall model's one, or the domain models' four.
DOMAINS = ("overall", "hemodynamic", "respiratory", "renal_metabolic", "neurological")
DIRECTION = {-1: "deteriorating", 0: "stable", 1: "improving"}

#: How many signals the console shows per domain. The rest are in the file.
WHY_TOP = 4

_CHANNEL = {"HR": "heart rate", "PULSE": "pulse", "MAP": "arterial mean",
            "SBP": "arterial systolic", "DBP": "arterial diastolic",
            "NBPS": "cuff systolic", "NBPD": "cuff diastolic", "NBPM": "cuff mean",
            "SPO2": "SpO2", "RESP": "respiratory rate", "CVP": "CVP",
            "IRREGHR": "irregular-rhythm fraction", "PVCRATE": "PVC rate", "HRV": "HR variability",
            "PNN50": "pNN50", "POORSIG": "poor-signal fraction", "RHYTHM": "rhythm",
            "ECTSTAT": "ectopy status", "shock": "shock index", "safi": "SpO2/FiO2"}
#: YAIB's lab concepts as build_labs.py names them (the A3 model's lab columns)
_LAB = {"alb": "albumin", "alp": "alkaline phosphatase", "alt": "ALT", "ast": "AST", "be": "base excess",
        "bicar": "bicarbonate", "bili": "bilirubin", "bili_dir": "direct bilirubin", "bnd": "band neutrophils",
        "bun": "urea nitrogen", "ca": "calcium", "cai": "ionised calcium", "ck": "creatine kinase",
        "crea": "creatinine", "crp": "CRP", "fgn": "fibrinogen", "glu": "glucose", "hgb": "haemoglobin",
        "inr_pt": "INR", "k": "potassium", "lact": "lactate", "lymph": "lymphocytes", "mch": "MCH",
        "mchc": "MCHC", "mcv": "MCV", "methb": "methaemoglobin", "mg": "magnesium", "na": "sodium",
        "neut": "neutrophils", "pco2": "pCO2", "ph": "pH", "phos": "phosphate", "plt": "platelets",
        "po2": "pO2", "ptt": "PTT", "tnt": "troponin T", "wbc": "white cell count"}
#: The A3 model's medication classes (Oracle_Overall_LightGBM_labs_meds.ipynb §5), where the key does not read
_MED = {"sedative_opioid": "sedative or opioid", "paralytic": "neuromuscular blocker",
        "antihypertensive": "antihypertensive infusion", "rate_control": "rate-control drug",
        "electrolyte": "electrolyte replacement", "fluid_bolus": "fluid bolus", "blood_product": "blood product"}
_STAT = {"mean": "mean", "median": "median", "min": "minimum", "max": "maximum",
         "std": "variability", "trend": "trend", "last": "last", "slope": "trend",
         "modal": "modal", "n": "changes", "delta": "change"}
#: build_circews.py's alarm thresholds behind <V>_crit_frac24 / <V>_crit_min_since
_CRIT = {"MAP": "< 65", "SPO2": "< 90", "HR": "> 130", "RESP": "> 30"}
#: ECG channels whose names hold an underscore (build_ecg.py RATIOS and DERIV)
_ECG = {"PVC_PM": "PVCs per minute", "ECT_PM": "ectopic beats per minute", "pvc_frac": "PVC share of beats",
        "svpb_frac": "SVPB share of beats", "norm_frac": "normal-beat share"}
#: build_chartvitals.py items and statistics (charted, not monitor, values)
_CHART = {"tv_obs": "tidal volume", "tv_spont": "spontaneous tidal volume", "minute_vol": "minute volume",
          "rr_spont": "spontaneous respiratory rate", "rr_total": "total respiratory rate (ventilator)",
          "peak_insp_press": "peak inspiratory pressure", "plateau_press": "plateau pressure",
          "mean_airway_press": "mean airway pressure", "total_peep": "total PEEP", "peep_set": "PEEP set",
          "tv_set": "tidal volume set", "rr_set": "respiratory rate set", "psv_level": "pressure support",
          "fio2": "FiO2", "o2_flow": "O2 flow", "o2_flow_extra": "O2 flow (second device)",
          "temp_c": "temperature", "temp_f": "temperature"}
_CHART_STAT = {"last": "last charted", "age_h": "hours since last charted", "min24": "minimum over 24 h",
               "max24": "maximum over 24 h", "mean24": "mean over 24 h", "delta24": "change over 24 h"}


def humanise(feature: str) -> str:
    """``NBPS_h8_last`` -> "cuff systolic, last in 8 h". Unknown shapes pass through."""
    import re
    if feature.startswith(("mon_", "ecg_")):
        text = _parity(feature, None, True)
        if text is not None:
            return text.rsplit(": ", 1)[0]
    if feature.startswith("lab_"):
        # build_labs.py: lab_<concept>_<last|min|max|mean> over the trailing 24 h
        concept, _, stat = feature[4:].rpartition("_")
        name = _LAB.get(concept, concept.replace("_", " "))
        return f"{name}, last in 24 h" if stat == "last" else f"{name}, {_STAT.get(stat, stat)} over 24 h"
    m = re.fullmatch(r"([A-Z0-9]+)_crit_(frac24|min_since)", feature)
    if m and m.group(1) in _CRIT:
        channel = _CHANNEL.get(m.group(1), m.group(1))
        return (f"{channel}, share of the last 24 h at {_CRIT[m.group(1)]}" if m.group(2) == "frac24"
                else f"{channel}, minutes since last at {_CRIT[m.group(1)]}")
    m = re.fullmatch(r"(.+)_(last|age_h|min24|max24|mean24|delta24)", feature)
    if m and m.group(1) in _CHART:
        return f"{_CHART[m.group(1)]}, {_CHART_STAT[m.group(2)]}"
    for head, name in _ECG.items():
        m = re.fullmatch(rf"{head}_h(\d+)_([a-z]+)", feature)
        if m:
            return f"{name}, {_STAT.get(m.group(2), m.group(2))} over {m.group(1)} h"
    m = re.fullmatch(r"shock_index_h(\d+)", feature)
    if m:
        return f"shock index, last in {m.group(1)} h"
    vaso = {"vaso_nee_now": "vasopressor load now (norepinephrine equivalents, mcg/kg/min)",
            "vaso_nee_30m_ago": "vasopressor load 30 min ago (norepinephrine equivalents, mcg/kg/min)",
            "vaso_nee_max_6h": "vasopressor load, maximum over 6 h (norepinephrine equivalents, mcg/kg/min)",
            "vaso_minutes_on": "minutes on vasopressors"}
    if feature in vaso:                      # the dose features (2026-12-02)
        return vaso[feature]
    if feature.startswith("med_") and feature.endswith("_30m"):
        cls = feature[4:-4]
        return f"{_MED.get(cls, cls.replace('_', ' '))} running or given in the last 30 min"
    head, _, rest = feature.partition("_")
    channel = _CHANNEL.get(head)
    if head == "ST":                         # ST_<lead>_h1_std: the lead comes first
        lead, _, rest = rest.partition("_")
        channel = f"ST segment, lead {lead}"
    if channel is None:
        return feature.replace("_", " ")
    m = re.fullmatch(r"lag(\d+)", rest)
    if m:
        # lag k is minute t-1-k since the edge fix of 2026-09-29 (build_raw.py): the last full
        # minute before the window's end is "1 min ago"
        return f"{channel}, {int(m.group(1)) + 1} min ago"
    m = re.fullmatch(r"h(\d+)_?([a-z]+).*", rest)
    if m:
        stat = _STAT.get(m.group(2), m.group(2))
        return f"{channel}, {stat} over {m.group(1)} h" if stat != "last" \
            else f"{channel}, last in {m.group(1)} h"
    return f"{channel}, {rest.replace('_', ' ')}"


# ---------------------------------------------------------------------------------------------------------
# describe(): one feature and its value in plain words with units, for the DeteriorationModel tool text
# (2026-12-02: the drivers in plain language). humanise() stays as the short label
# the console's ML panel uses.
# ---------------------------------------------------------------------------------------------------------
#: Monitor channels (build_raw.py / build_circews.py): name, unit
_MONITOR = {"HR": ("heart rate", "/min"), "PULSE": ("pulse rate (pulse oximeter)", "/min"),
            "MAP": ("mean arterial pressure (arterial line)", "mmHg"),
            "SBP": ("systolic arterial pressure (arterial line)", "mmHg"),
            "DBP": ("diastolic arterial pressure (arterial line)", "mmHg"),
            "NBPS": ("systolic cuff pressure", "mmHg"), "NBPD": ("diastolic cuff pressure", "mmHg"),
            "NBPM": ("mean cuff pressure", "mmHg"), "SPO2": ("SpO2", "%"),
            "RESP": ("respiratory rate (monitor)", "/min"), "CVP": ("central venous pressure", "mmHg")}
#: ECG channels (build_ecg.py): name, unit, whether the value is a 0-1 share shown as %
_ECG_CH = {"HRV": ("heart-rate variability", "", False), "PNN50": ("pNN50", "%", False),
           "IRREGHR": ("share of irregular rhythm", "%", False), "PVCRATE": ("PVC rate", "/min", False),
           "PVC_PM": ("PVCs per minute", "/min", False), "ECT_PM": ("ectopic beats per minute", "/min", False),
           "pvc_frac": ("share of beats that are PVCs", "%", True),
           "svpb_frac": ("share of beats that are supraventricular extrasystoles", "%", True),
           "norm_frac": ("share of normal beats", "%", True),
           "RHYTHM": ("rhythm status", "", False), "ECTSTAT": ("ectopy status", "", False),
           "POORSIG": ("poor-signal indicator of the ECG", "", False)}
#: Laboratory units as MIMIC-III charts them (the most frequent valueuom per itemid)
_LAB_UNIT = {"alb": "g/dL", "alp": "IU/L", "alt": "IU/L", "ast": "IU/L", "be": "mEq/L", "bicar": "mEq/L",
             "bili": "mg/dL", "bili_dir": "mg/dL", "bnd": "%", "bun": "mg/dL", "ca": "mg/dL", "cai": "mmol/L",
             "ck": "IU/L", "crea": "mg/dL", "crp": "mg/L", "fgn": "mg/dL", "glu": "mg/dL", "hgb": "g/dL",
             "inr_pt": "", "k": "mEq/L", "lact": "mmol/L", "lymph": "%", "mch": "pg", "mchc": "%", "mcv": "fL",
             "methb": "%", "mg": "mg/dL", "na": "mEq/L", "neut": "%", "pco2": "mmHg", "ph": "", "phos": "mg/dL",
             "plt": "K/uL", "po2": "mmHg", "ptt": "s", "tnt": "ng/mL", "wbc": "K/uL"}
#: Charted ventilator and oxygen items (build_chartvitals.py): name, unit
_CHART_D = {"tv_obs": ("tidal volume", "mL"), "tv_spont": ("spontaneous tidal volume", "mL"),
            "minute_vol": ("minute volume", "L/min"), "rr_spont": ("spontaneous respiratory rate", "/min"),
            "rr_total": ("total respiratory rate (ventilator)", "/min"),
            "peak_insp_press": ("peak inspiratory pressure", "cmH2O"), "plateau_press": ("plateau pressure", "cmH2O"),
            "mean_airway_press": ("mean airway pressure", "cmH2O"), "total_peep": ("total PEEP", "cmH2O"),
            "peep_set": ("set PEEP", "cmH2O"), "tv_set": ("set tidal volume", "mL"),
            "rr_set": ("set respiratory rate", "/min"), "psv_level": ("pressure support", "cmH2O"),
            "fio2": ("FiO2", "%"), "o2_flow": ("oxygen flow", "L/min"),
            "o2_flow_extra": ("oxygen flow (second device)", "L/min"), "temp_c": ("temperature", "°C")}
_CRIT_D = {"MAP": ("below", 65), "SPO2": ("below", 90), "HR": ("above", 130), "RESP": ("above", 30)}
_MED_D = {"vasopressor": "a vasopressor", "inotrope": "an inotrope", "sedative_opioid": "a sedative or opioid",
          "paralytic": "a neuromuscular blocker", "antihypertensive": "an antihypertensive infusion",
          "rate_control": "a rate-control drug", "insulin": "insulin", "diuretic": "a diuretic",
          "heparin": "heparin", "electrolyte": "electrolyte replacement", "antibiotic": "an antibiotic",
          "fluid_bolus": "a fluid bolus", "blood_product": "a blood product"}
_VASO_D = {"vaso_nee_now": ("vasopressor load now", "mcg/kg/min norepinephrine equivalents"),
           "vaso_nee_30m_ago": ("vasopressor load 30 min ago", "mcg/kg/min norepinephrine equivalents"),
           "vaso_nee_max_6h": ("highest vasopressor load in the last 6 h", "mcg/kg/min norepinephrine equivalents"),
           "vaso_minutes_on": ("time on vasopressors", "min")}


def _num(value: float, sign: bool = False) -> str:
    """A value to three significant digits, without scientific notation."""
    v = float(value)
    if v == 0:
        return "0"
    text = f"{v:,.0f}" if abs(v) >= 1000 else f"{float(f'{v:.3g}'):g}"
    if "e" in text:
        text = f"{v:.4f}".rstrip("0").rstrip(".")
    return f"+{text}" if sign and v > 0 else text


def _with(value, unit: str = "", sign: bool = False) -> str:
    if value is None or value != value:
        return "no value"
    return f"{_num(value, sign)} {unit}".strip()


def _stat_phrase(stat: str, name: str, hours: str, value, unit: str, share: bool = False) -> str:
    """'<what> over the last N h: <value unit>' for the circEWS / ECG statistics."""
    if share and value is not None and value == value:
        value = 100 * float(value)
    span = f"the last {hours} h"
    if stat == "trend":
        per_hour = None if value is None or value != value else 60 * float(value)   # slope per minute -> per hour
        return f"trend of the {name} over {span}: {_with(per_hour, f'{unit} per hour'.strip(), sign=True)}"
    what = {"mean": f"mean {name} over {span}", "median": f"median {name} over {span}",
            "min": f"lowest {name} in {span}", "max": f"highest {name} in {span}",
            "std": f"variability (standard deviation) of the {name} over {span}",
            "iqr": f"spread (interquartile range) of the {name} over {span}",
            "last": f"latest {name} (within {span})",
            "delta": f"change in the {name} over {span} (latest minus earliest)",
            "rmssd": f"minute-to-minute variability (RMSSD) of the {name} over {span}"}.get(stat)
    if what is None:
        return f"{name}, {stat} over {span}: {_with(value, unit)}"
    return f"{what}: {_with(value, unit, sign=stat == 'delta')}"



# ---------------------------------------------------------------------------------------------------------
# The parity block (2026-12-02, PLAN_PARITY step 7; icu_gold.monitor_features): the monitor and ECG inputs
# computed from the agent's own Vitals text. Names: mon_raw_<ch>_lag<k>, mon_hh<j>_<field>, mon_<H>h_<ch>_<stat>,
# mon_<H>h_<outside>, mon_cuff_<x>, ecg_hh<j>_<field>, ecg_<H>h_<stat>, ecg_rhythm_<class>.
# ---------------------------------------------------------------------------------------------------------
_PAR_CH = {"HR": ("heart rate", "/min"), "SBP": ("systolic arterial pressure (arterial line)", "mmHg"),
           "DBP": ("diastolic arterial pressure (arterial line)", "mmHg"),
           "MAP": ("mean arterial pressure (arterial line)", "mmHg"), "CVP": ("central venous pressure", "mmHg"),
           "SPO2": ("SpO2", "%"), "RESP": ("respiratory rate (monitor)", "/min")}
_PAR_LIMIT = {"HR_below": ("heart rate", "below 60/min"), "HR_above": ("heart rate", "above 100/min"),
              "MAP_below": ("mean arterial pressure", "below 65 mmHg"), "SPO2_below": ("SpO2", "below 94 %"),
              "RESP_above": ("respiratory rate", "above 25/min")}
_PAR_RHYTHM = {"sinus": "sinus rhythm", "af_flutter": "atrial fibrillation or flutter", "paced": "a paced rhythm",
               "other": "another rhythm"}


def _half_hour(j: int) -> str:
    return "the half hour that just ended" if j == 0 else f"the half hour {30 * j}-{30 * (j + 1)} min before"


def _yes(value, missing) -> str:
    return "no value" if missing else ("yes" if value else "no")


def _parity(feature: str, value, missing: bool) -> Optional[str]:
    """describe() for the parity block; None when the name is not one of its shapes."""
    import re
    m = re.fullmatch(r"mon_raw_([A-Z0-9]+)_lag(\d+)", feature)
    if m and m.group(1) in _PAR_CH:
        name, unit = _PAR_CH[m.group(1)]
        return f"{name} {int(m.group(2)) + 1} min ago: {_with(value, unit)}"
    m = re.fullmatch(r"mon_hh(\d)_(.+)", feature)
    if m:
        j, field = int(m.group(1)), m.group(2)
        when = _half_hour(j)
        if field == "monitored":
            return f"monitored minutes in {when}: {_with(value, 'min')}"
        if field == "art":
            return f"arterial line recording in {when}: {_yes(value, missing)}"
        if field in _PAR_LIMIT:
            name, limit = _PAR_LIMIT[field]
            return f"minutes with the {name} {limit} in {when}: {_with(value, 'min')}"
        ch, _, stat = field.rpartition("_")
        if ch in _PAR_CH and stat in ("med", "min", "max"):
            name, unit = _PAR_CH[ch]
            what = {"med": "median", "min": "lowest", "max": "highest"}[stat]
            return f"{what} {name} in {when}: {_with(value, unit)}"
    m = re.fullmatch(r"mon_(\d+)h_(.+)", feature)
    if m:
        hours, rest = m.group(1), m.group(2)
        if rest == "monitored":
            return f"monitored minutes in the last {hours} h: {_with(value, 'min')}"
        if rest in _PAR_LIMIT:
            name, limit = _PAR_LIMIT[rest]
            return f"minutes with the {name} {limit} in the last {hours} h: {_with(value, 'min')}"
        ch, _, stat = rest.rpartition("_")
        if ch in _PAR_CH:
            name, unit = _PAR_CH[ch]
            if stat == "slope":
                return f"trend of the {name} over the last {hours} h: {_with(value, f'{unit} per hour'.strip(), sign=True)}"
            if stat == "n":
                return f"half hours with a {name} reading in the last {hours} h: {_with(value)}"
            what = {"med": f"median {name} over the last {hours} h", "low": f"lowest {name} in the last {hours} h",
                    "high": f"highest {name} in the last {hours} h"}.get(stat)
            if what:
                return f"{what}: {_with(value, unit)}"
    cuff = {"mon_cuff_last_sys": ("latest cuff systolic pressure", "mmHg"),
            "mon_cuff_last_dia": ("latest cuff diastolic pressure", "mmHg"),
            "mon_cuff_last_mean": ("latest cuff mean pressure", "mmHg"),
            "mon_cuff_last_age": ("time since the latest cuff reading", "min"),
            "mon_cuff_n_4h": ("cuff readings in the last 4 h", ""),
            "mon_cuff_mean_low_4h": ("lowest cuff mean pressure in the last 4 h", "mmHg"),
            "mon_cuff_mean_low_24h": ("lowest cuff mean pressure in the last 24 h", "mmHg"),
            "mon_cuff_sys_low_24h": ("lowest cuff systolic pressure in the last 24 h", "mmHg")}
    if feature in cuff:
        name, unit = cuff[feature]
        return f"{name}: {_with(value, unit)}"
    m = re.fullmatch(r"ecg_hh(\d)_(.+)", feature)
    if m:
        when, field = _half_hour(int(m.group(1))), m.group(2)
        what = {"irregular": ("share of irregular rhythm", "%"), "pvc_mean": ("PVCs per minute (mean)", "/min"),
                "pvc_max": ("PVCs per minute (highest)", "/min"), "svpb_mean": ("SVPBs per minute (mean)", "/min"),
                "svpb_max": ("SVPBs per minute (highest)", "/min"), "st_mm": ("largest ST deviation", "mm")}.get(field)
        if what:
            return f"{what[0]} in {when}: {_with(value, what[1], sign=field == 'st_mm')}"
        if field == "st_paced":
            return f"ST not assessable because of pacing in {when}: {_yes(value, missing)}"
    m = re.fullmatch(r"ecg_(\d+)h_(.+)", feature)
    if m:
        hours, stat = m.group(1), m.group(2)
        if stat == "paced_share":
            return (f"share of half hours with a paced rhythm in the last {hours} h: "
                    f"{_with(None if missing else 100 * float(value), '%')}")
        what = {"irregular_mean": (f"mean share of irregular rhythm over the last {hours} h", "%"),
                "pvc_max": (f"highest PVC rate in the last {hours} h", "/min"),
                "svpb_max": (f"highest SVPB rate in the last {hours} h", "/min"),
                "st_absmax": (f"largest ST deviation in the last {hours} h", "mm")}.get(stat)
        if what:
            return f"{what[0]}: {_with(value, what[1], sign=stat == 'st_absmax')}"
    m = re.fullmatch(r"ecg_rhythm_(.+)", feature)
    if m:
        if m.group(1) == "age":
            return f"time since the rhythm was last charted: {_with(value, 'min')}"
        if m.group(1) in _PAR_RHYTHM:
            return f"rhythm last charted by the nurse is {_PAR_RHYTHM[m.group(1)]}: {_yes(value, missing)}"
    return None


def describe(feature: str, value=None) -> str:
    """One model input and its value in plain words with units.

    ``HR_h4_trend`` -2.1e-2 -> "trend of the heart rate over the last 4 h: -1.26 /min per hour". Unknown shapes
    fall back to :func:`humanise`. ``value`` None or NaN reads as "no value" (not measured in that span).
    """
    import math
    import re
    missing = value is None or (isinstance(value, float) and math.isnan(value))
    if feature.startswith(("mon_", "ecg_")):
        text = _parity(feature, value, missing)
        if text is not None:
            return text
    if feature in _VASO_D:
        name, unit = _VASO_D[feature]
        return f"{name}: {_with(value, unit)}"
    m = re.fullmatch(r"med_(.+)_30m", feature)
    if m and m.group(1) in _MED_D:
        return (f"{_MED_D[m.group(1)]} running or given in the last 30 min: "
                f"{'no value' if missing else 'yes' if value else 'no'}")
    m = re.fullmatch(r"lab_(.+)_(last|min|max|mean)", feature)
    if m and m.group(1) in _LAB:
        name, unit = _LAB[m.group(1)], _LAB_UNIT.get(m.group(1), "")
        what = {"last": f"latest {name} (last 24 h)", "min": f"lowest {name} in the last 24 h",
                "max": f"highest {name} in the last 24 h", "mean": f"mean {name} over the last 24 h"}[m.group(2)]
        return f"{what}: {_with(value, unit)}"
    m = re.fullmatch(r"([A-Z0-9]+)_crit_(frac24|min_since)", feature)
    if m and m.group(1) in _CRIT_D:
        name, unit = _MONITOR[m.group(1)]
        side, limit = _CRIT_D[m.group(1)]
        if m.group(2) == "frac24":
            return (f"share of the last 24 h with the {name} {side} {limit} {unit}: "
                    f"{_with(None if missing else 100 * float(value), '%')}")
        # index of the latest minute past the limit, 0 = minute t-1 (build_circews.py)
        return (f"{name} last {side} {limit} {unit}: "
                + ("not in the last 24 h" if missing else f"{_num(float(value) + 1)} min ago"))
    m = re.fullmatch(r"shock_index_h(\d+)", feature)
    if m:
        return f"shock index (highest heart rate / lowest systolic pressure, last {m.group(1)} h): {_with(value)}"
    m = re.fullmatch(r"([A-Z0-9]+)_lag(\d+)", feature)
    if m and m.group(1) in _MONITOR:
        name, unit = _MONITOR[m.group(1)]
        return f"{name} {int(m.group(2)) + 1} min ago: {_with(value, unit)}"
    m = re.fullmatch(r"([A-Z0-9]+)_h(\d+)_(mean|median|trend|min|max|std|iqr|last|delta|rmssd)", feature)
    if m and m.group(1) in _MONITOR:
        name, unit = _MONITOR[m.group(1)]
        return _stat_phrase(m.group(3), name, m.group(2), value, unit)
    m = re.fullmatch(r"ST_([A-Za-z0-9]+)_h(\d+)_([a-z]+)", feature)
    if m:
        return _stat_phrase(m.group(3), f"ST deviation in lead {m.group(1)}", m.group(2), value, "mm")
    m = re.fullmatch(r"([A-Za-z0-9]+(?:_[a-z]+)?)_h(\d+)_(modal_frac|n_changes|[a-z]+)", feature)
    if m and m.group(1) in _ECG_CH:
        name, unit, share = _ECG_CH[m.group(1)]
        if m.group(3) == "modal_frac":
            return (f"share of the last {m.group(2)} h in the most frequent {name}: "
                    f"{_with(None if missing else 100 * float(value), '%')}")
        if m.group(3) == "n_changes":
            return f"changes of the {name} in the last {m.group(2)} h: {_with(value)}"
        return _stat_phrase(m.group(3), name, m.group(2), value, unit, share)
    if feature == "safi":
        return f"SpO2/FiO2 ratio (latest values): {_with(value)}"
    m = re.fullmatch(r"(.+)_(last|age_h|min24|max24|mean24|delta24)", feature)
    if m and m.group(1) in _CHART_D:
        name, unit = _CHART_D[m.group(1)]
        stat = m.group(2)
        if stat == "age_h":
            return f"time since the {name} was last charted: {'never in the last 24 h' if missing else _with(value, 'h')}"
        what = {"last": f"latest charted {name}", "min24": f"lowest charted {name} in the last 24 h",
                "max24": f"highest charted {name} in the last 24 h", "mean24": f"mean charted {name} over the last 24 h",
                "delta24": f"change in the charted {name} over the last 24 h"}[stat]
        return f"{what}: {_with(value, unit, sign=stat == 'delta24')}"
    static = {"age": ("age", "years"), "weight_kg": ("weight", "kg"), "height_cm": ("height", "cm"),
              "bmi": ("body mass index", "kg/m²")}
    if feature in static:
        return f"{static[feature][0]}: {_with(value, static[feature][1])}"
    if feature == "sex_male":
        return f"sex: {'no value' if missing else 'male' if value else 'female'}"
    if feature == "t_h":
        return f"time since ICU admission: {_with(value, 'h')}"
    if feature == "log1p_t_h":
        return f"time since ICU admission: {_with(None if missing else math.expm1(float(value)), 'h')}"
    if feature in ("tod_sin", "tod_cos"):
        return "time of day"
    if feature == "is_night":
        return f"night (22:00 to 07:00): {'no value' if missing else 'yes' if value else 'no'}"
    return f"{humanise(feature)}: {_with(value)}"


def _scores(path: Path) -> dict:
    """Per-domain leave-one-patient-out skill, from the CSV beside the table."""
    out = {}
    csv_path = path.with_name("loso_scores.csv")
    if not csv_path.exists():
        return out
    with csv_path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row.get("model") != "LightGBM":
                continue
            # The all-patient notebook scores per cohort (all / dense / sampled) of its
            # one overall model; the console shows the "all" row as that model's skill.
            if "domain" not in row:
                if row.get("cohort") != "all":
                    continue
                row = {**row, "domain": "overall"}

            def number(key):
                try:
                    return round(float(row[key]), 3)
                except (KeyError, TypeError, ValueError):
                    return None
            out[row["domain"]] = {
                "det_auroc_within": number("det_auroc_within"),
                "det_patients": int(float(row["det_patients"])) if row.get("det_patients") else None,
                "balanced_acc": number("balanced_acc"),
                "n_windows": int(float(row["n"])) if row.get("n") else None,
            }
    return out


class MlRuns:
    """The predictions for one console run directory."""

    def __init__(self, rundir: Path, predictions: Optional[Path] = None,
                 copies: Optional[dict] = None):
        # Imported here, not at module level: the blind console stays
        # dependency-free, and only a developer session pays for pandas.
        import pandas as pd

        self.path = Path(predictions or DEFAULT_PREDICTIONS)
        self.by_window: dict = {}
        self.meta: dict = {"available": False, "source": str(self.path)}
        if not self.path.exists():
            return
        raw = self.path.read_bytes()
        frame = pd.read_parquet(self.path)
        # "run/alias" since 2026-09-24 (the test waves reuse aliases); the first
        # word of the run before that, which older prediction files still carry.
        prefix = f"{Path(rundir).name}/"
        if not frame["alias"].str.startswith(prefix).any():
            prefix = f"{Path(rundir).name.split('_')[0]}_"
        # ``copies`` ("source_run/source_alias" -> alias here): a study or an Oracle
        # check holds patients copied under new aliases from the run they were labelled in.
        self.local = ((lambda key: copies.get(key)) if copies else
                      (lambda key: key[len(prefix):] if key.startswith(prefix) else None))
        mine = frame[frame["alias"].map(self.local).notna()]
        for (key, window_id), rows in mine.groupby(["alias", "window_id"], sort=False):
            domains = {}
            for row in rows.itertuples():
                domains[row.domain] = {
                    "label": DIRECTION.get(int(row.y_pred), "stable"),
                    "p": {"det": round(float(row.p_det), 3),
                          "stable": round(float(row.p_stable), 3),
                          "imp": round(float(row.p_imp), 3)},
                }
            first = rows.iloc[0]
            self.by_window[(self.local(key), window_id)] = {
                "window_id": window_id,
                "end_min": int(first["end_min"]),
                "monitor_in_window": bool(rows["monitor_in_window"].any()),
                "domains": domains,
            }
        self._attach_why(prefix)
        self.meta = {
            "available": bool(self.by_window),
            "source": str(self.path),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "patients_in_model": int(frame["alias"].nunique()),
            "patients_here": len({a for a, _ in self.by_window}),
            "scores": _scores(self.path),
            "why_available": getattr(self, "why_available", False),
        }

    def _attach_why(self, prefix: str) -> None:
        """Per-signal contributions from ``loso_shap.parquet``, if it exists.

        Written by §8 of the notebook from the same leave-one-patient-out folds
        that made the predictions (asserted identical there), as the log-odds of
        deteriorating vs stable summed per vital sign. Positive pushes toward
        deteriorating. Only the strongest ``WHY_TOP`` signals per domain travel
        to the page.
        """
        import pandas as pd
        path = self.path.with_name("loso_shap.parquet")
        self.why_available = path.exists()
        if not path.exists():
            return
        frame = pd.read_parquet(path)
        frame = frame[frame["alias"].map(self.local).notna()]
        frame = frame.assign(_abs=frame["contribution"].abs())
        for (key, window_id, domain), rows in frame.groupby(["alias", "window_id", "domain"],
                                                             sort=False):
            entry = self.by_window.get((self.local(key), window_id))
            if entry is None or domain not in entry["domains"]:
                continue
            top = rows.sort_values("_abs", ascending=False).head(WHY_TOP)
            first = rows.iloc[0]
            entry["domains"][domain]["why"] = {
                "scale": "log-odds, deteriorating vs stable",
                "bias": round(float(first["bias"]), 3),
                "total": round(float(first["logodds_det_vs_stable"]), 3),
                "signals": [
                    {"signal": r.signal, "contribution": round(float(r.contribution), 3),
                     "feature": humanise(r.top_feature),
                     "value": None if pd.isna(r.top_value) else round(float(r.top_value), 2)}
                    for r in top.itertuples()],
            }

    def window(self, alias: str, window_id: str) -> Optional[dict]:
        return self.by_window.get((alias, window_id))

    def __contains__(self, key) -> bool:
        return key in self.by_window

    def __len__(self) -> int:
        return len(self.by_window)
