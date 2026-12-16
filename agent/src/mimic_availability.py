"""When a row became readable, for the sources MIMIC-III gives no result time.

``mimic_clock`` decides on the timestamps a row carries. Three sources carry the wrong
one for that question: ``LABEVENTS.charttime`` is the draw, ``MICROBIOLOGYEVENTS`` the
specimen, a radiology report's ``charttime`` the study. Filtering them on it serves a
potassium the moment the blood leaves the patient and an *E. coli* with its
sensitivities the moment the culture is taken (2026-10-14: in 14 %, 28 % and 20 % of
the 708 test windows). A canary test cannot find this - the rows are filtered
correctly, on the wrong clock.

So each such row gets an availability time: ``charttime + delay``, the delay measured
on MIMIC-IV, same hospital and laboratory (``tools/build_availability_delays.py`` ->
``availability_delays.json``). The median is the rule; ``MIRA_AVAILABILITY_QUANTILE=p90``
is the sensitivity analysis. A culture is not one result, so it is staged. Where a lab
result was copied into the ICU chart, the copy's storetime gives its real result time and
the median is not needed (:func:`lab_result_times`).

LABEVENTS also runs on a different clock: for most of the date-shifted year it is exactly
60 minutes behind MetaVision, which the flowsheet, the monitor, the infusions, the cultures
and the radiology reports all share (daylight saving in one system and not the other;
``tools/build_lab_clock_offsets.py``; MIT-LCP/mimic-code issue #784). :func:`lab_clock_shift`
moves a lab onto the record's clock, admission by admission as the maintainers recommend,
before any delay is added.

Nothing imports from the rest of the port: the physician console
(``oracle/tools/label_review_gui.py``) loads this file by path, so both readers apply the
same clock and the same delays. The delay table holds aggregates only; the per-stay clock
table lives in ``raw/``. See the planning note ``PLAN_AVAILABILITY.md``.

What an infusion running at the edge shows is decided here too (2026-10-30): its rate in
the unit it is dosed by, how that rate got there, a fluid's volume so far, the vasopressor
load - never its end, total or how it ended, which the console leaked until then (canary
test).
"""

from __future__ import annotations

import json
import math
import os
from functools import lru_cache
from pathlib import Path
from typing import Optional

DELAYS_PATH = Path(__file__).with_name("availability_delays.json")
LAB_CLOCK_PATH = Path(__file__).with_name("raw") / "lab_clock_offsets.parquet"
LAB_RESULTS_PATH = Path(__file__).with_name("raw") / "lab_result_times.parquet"
QUANTILES = ("p50", "p90")

#: Culture stages in the order a ward learns them. ``positive_flag`` exists for blood
#: cultures only - the bottle signals and the ward is called with the Gram stain; on
#: other specimens the first result is a Gram stain done on every sample, which does not
#: say what will grow, so they go straight to the organism.
STAGES = ("pending", "positive_flag", "organism", "sensitivities")

RESPIRATORY_SPECIMENS = frozenset({"SPUTUM", "BRONCHOALVEOLAR LAVAGE", "BRONCHIAL WASHINGS",
                                   "MINI-BAL", "TRACHEAL ASPIRATE", "BRONCHIAL BRUSH"})
MRSA_SPECIMENS = frozenset({"MRSA SCREEN", "STAPH AUREUS SCREEN"})


def quantile() -> str:
    """``p50`` (the rule) unless the run asks for the sensitivity analysis."""
    value = os.environ.get("MIRA_AVAILABILITY_QUANTILE", "p50").strip().lower()
    if value not in QUANTILES:
        raise ValueError(f"MIRA_AVAILABILITY_QUANTILE must be one of {QUANTILES}, got {value!r}")
    return value


@lru_cache(maxsize=1)
def table() -> dict:
    return json.loads(DELAYS_PATH.read_text())


def _pick(entry: Optional[dict]) -> Optional[float]:
    if not entry or not entry.get("n", 1):
        return None
    return float(entry[quantile()])


def describe() -> str:
    """One line for run metadata and the methods: which rule produced this view."""
    return (f"labs at their ICU-chart result time where copied, else draw + MIMIC-IV "
            f"{quantile()} delay; cultures and radiology at specimen/study + MIMIC-IV {quantile()} "
            f"delay ({table().get('built')})")


# ---------------------------------------------------------------- laboratory

def lab_delay(itemid=None, category: Optional[str] = None) -> float:
    """Minutes from draw to result for one analyte: its own delay, else its category's."""
    t = table()
    found = _pick(t["lab_itemid"].get(str(int(itemid)))) if itemid is not None and not _nan(itemid) else None
    if found is None and category:
        found = _pick(t["lab_category"].get(str(category).strip().lower()))
    return found if found is not None else _pick(t["lab_default"])


def lab_delay_by_name(name: str) -> float:
    """Minutes from draw to result for a lab named ``"Label (Fluid)"`` - the rule both readers use.

    The physician console has the name and no itemid, so the agent looks results up the
    same way. Where two itemids share a name (a blood-gas and a laboratory glucose or
    haemoglobin) the slower turnaround is taken.
    """
    t = table()
    entry = t["lab_name"].get(str(name).strip())
    return float(entry[quantile()]) if entry else _pick(t["lab_default"])


@lru_cache(maxsize=1)
def _lab_clock() -> dict:
    """{icustay_id: [(from_min, offset_min), ...]}, segments in time order."""
    if not LAB_CLOCK_PATH.exists():
        raise FileNotFoundError(
            f"{LAB_CLOCK_PATH} is missing - run tools/build_lab_clock_offsets.py. Without it "
            "every summer lab result would be served an hour early.")
    import pandas as pd

    frame = pd.read_parquet(LAB_CLOCK_PATH)
    out: dict = {}
    for stay, from_min, offset in zip(frame["icustay_id"], frame["from_min"], frame["offset_min"]):
        out.setdefault(int(stay), []).append((-math.inf if _nan(from_min) else float(from_min),
                                              float(offset)))
    return {k: sorted(v) for k, v in out.items()}


def lab_clock_shift(icustay_id, minutes) -> list[float]:
    """Minutes to add to LABEVENTS times (minutes after ICU admission) of one stay.

    0 or 60. A stay outside the table - CareVue, or a fixture - is left as it is.
    """
    segments = _lab_clock().get(int(icustay_id)) if icustay_id is not None else None
    values = list(minutes)
    if not segments:
        return [0.0] * len(values)
    out = []
    for m in values:
        shift = segments[0][1]
        for start, offset in segments:
            if not _nan(m) and m >= start:
                shift = offset
        out.append(shift)
    return out


@lru_cache(maxsize=512)
def lab_result_times(icustay_id) -> dict:
    """{LABEVENTS row_id: (shift_min, delay_min)} for one stay's results MetaVision copied.

    The copy's storetime is when the result reached the ICU chart - a real result time,
    where the median is only an estimate (``tools/build_lab_result_times.py``; 64 % of
    the lab rows of MetaVision stays, 78 % of those drawn in the unit). ``shift_min`` is
    that row's own clock offset, ``delay_min`` the copy's storetime minus its charttime.
    A row not in the table falls back to :func:`lab_clock_shift` and the median.
    """
    if icustay_id is None:
        return {}
    if not LAB_RESULTS_PATH.exists():
        raise FileNotFoundError(
            f"{LAB_RESULTS_PATH} is missing - run tools/build_lab_result_times.py.")
    import pyarrow.parquet as pq

    table = pq.read_table(LAB_RESULTS_PATH, columns=["row_id", "shift_min", "delay_min"],
                          filters=[("icustay_id", "==", int(icustay_id))]).to_pydict()
    return {int(r): (float(s), float(d))
            for r, s, d in zip(table["row_id"], table["shift_min"], table["delay_min"])}


# ---------------------------------------------------------------- radiology

def radiology_delay(study_offset: float) -> float:
    """Minutes from study to report. Emergency-department films are read faster."""
    phase = "pre_icu" if study_offset < 0 else "icu"
    return _pick(table()["radiology"][phase])


# ---------------------------------------------------------------- microbiology

def micro_class(spec_type_desc) -> str:
    spec = str(spec_type_desc or "").strip().upper()
    if spec.startswith("BLOOD CULTURE"):
        return "blood_culture"
    if spec.startswith("URINE"):
        return "urine"
    if spec in RESPIRATORY_SPECIMENS:
        return "respiratory"
    if spec in MRSA_SPECIMENS:
        return "mrsa_screen"
    if spec == "STOOL":
        return "stool"
    return "other"


def micro_delays(spec_type_desc) -> dict:
    """Minutes from specimen to each stage, for this specimen's class.

    A stage measured on fewer than 100 specimens borrows the ``other`` class's figure,
    and the stages are made monotone - sensitivities never before the organism.
    """
    micro = table()["micro"]
    own, other = micro[micro_class(spec_type_desc)], micro["other"]
    out, floor = {}, 0.0
    for stage in ("positive_flag", "organism", "sensitivities"):
        if stage not in own:
            continue
        value = _pick(own[stage]) if own[stage].get("n", 0) >= 100 else _pick(other[stage])
        floor = max(floor, value)
        out[stage] = floor
    out["negative_final"] = _pick(own["negative_final"])
    return out


def culture_stage(spec_type_desc, positive: bool, taken_offset: float, cutoff: float) -> str:
    """What the ward knew about one specimen at ``cutoff``.

    ``pending``, then for a positive specimen ``positive_flag`` (blood cultures),
    ``organism`` and ``sensitivities``; a negative one becomes ``no_growth`` at its
    final report. A positive culture is ``pending`` until its first stage, so before
    then it cannot be told from a negative one - as on the ward.
    """
    delays = micro_delays(spec_type_desc)
    age = cutoff - taken_offset
    if not positive:
        return "no_growth" if age >= delays["negative_final"] else "pending"
    reached = "pending"
    for stage in ("positive_flag", "organism", "sensitivities"):
        if stage in delays and age >= delays[stage]:
            reached = stage
    return reached


# ---------------------------------------------------------------- running infusions

#: Vasopressor load in norepinephrine equivalents, mcg/kg/min (Kotani et al. 2023, Crit
#: Care 27:29, corrected 2025); vasopressin enters in units/min. Only the agents MetaVision
#: charts in this cohort; inotropes (dobutamine, milrinone) are not vasopressors here.
NOREPINEPHRINE_EQUIVALENTS = {"Norepinephrine": 1.0, "Epinephrine": 1.0, "Dopamine": 0.01,
                              "Phenylephrine": 0.06, "Vasopressin": 2.5}
#: The unit a drug is dosed by, where MetaVision charts another (vasopressin per hour).
CLINICAL_UNITS = {("Vasopressin", "units/hour"): ("units/min", 1 / 60)}
#: How far back a running infusion's trend reaches.
TREND_MINUTES = 360
#: Two rows of one drug closer than this are one run (MetaVision closes a row and opens
#: the next at every rate change, so they abut).
RUN_GAP_MINUTES = 5


def number_text(value) -> str:
    """A charted number as the console's ``fmtVal`` prints it: MetaVision's computed rates
    (4.04097) cut to 2 decimals, 1 from 10 up; anything with fewer decimals as it is."""
    text = f"{float(value):.10g}"
    if "." not in text or "e" in text or len(text.split(".")[1]) < 4:
        return text
    rounded = round(float(value), 1 if abs(float(value)) >= 10 else 2)
    return f"{rounded:g}"


def drug_name(label) -> str:
    """The D_ITEMS label without the console's "IN " prefix."""
    name = str(label or "").strip()
    return name[3:] if name.startswith("IN ") else name


def clinical_rate(label, rate, unit) -> tuple:
    """``(rate, unit)`` in the unit the drug is dosed by; ``(None, unit)`` without a rate.

    A MetaVision row runs at one rate from start to end - a change opens a new row - so
    the rate of the row running at the edge is what the pump showed then. A weight-based
    drug is charted per kg already (``rateuom`` mcg/kg/min, with ``patientweight``). Taken
    to 4 decimals first, as the console's payload stores it (``extract._clean``).
    """
    if _nan(rate):
        return None, unit
    to, factor = CLINICAL_UNITS.get((drug_name(label), unit), (unit, 1.0))
    return round(round(float(rate), 4) * factor, 6), to


def given_so_far_ml(rate, unit, start: float, cutoff: float) -> Optional[float]:
    """Volume a fluid running at the edge has run in by then: rate x time elapsed.

    Reproduces ``amount`` x elapsed / span exactly (1,450 running rows, 2026-10-30) without
    reading the row's end or total. Fluids only: for a drug the rate per kg is what a
    clinician reads, not a cumulative dose (2026-10-30).
    """
    if _nan(rate) or unit != "mL/hour" or start is None:
        return None
    return float(rate) * max(0.0, cutoff - start) / 60.0


def rate_trend(segments, cutoff: float, minutes: float = TREND_MINUTES) -> dict:
    """How the rate of a drug running at ``cutoff`` got there, from its earlier rows.

    ``segments``: ``(start, end, rate)`` of one drug in one unit, ``end`` None for a row
    still running. Every row that ended did so before ``cutoff``, so nothing here is
    future. Returns ``rate`` (now), ``since`` (when this rate began), ``previous`` (the
    rate before it in the same run, None if the run began at ``since``) and ``max`` over
    the last ``minutes``; empty if nothing runs.
    """
    # a running row (end None) sorts after a row that ended at the same start
    rows = sorted(((float(s), None if e is None else float(e), float(r))
                   for s, e, r in segments if s is not None and not _nan(r)),
                  key=lambda x: (x[0], math.inf if x[1] is None else x[1], x[2]))
    running = [x for x in rows if x[1] is None]
    if not running:
        return {}
    start, _, now = running[-1]
    since, previous = start, None
    for s, e, r in reversed([x for x in rows if x[1] is not None and x[0] < start]):
        if e < since - RUN_GAP_MINUTES:
            break                                       # the drug was off: a new run
        if round(r, 6) != round(now, 6):
            previous = r
            break
        since = s
    recent = [r for s, e, r in rows if (cutoff if e is None else e) >= cutoff - minutes]
    return {"rate": now, "since": since, "previous": previous, "max": max(recent)}


def norepinephrine_equivalents(running) -> Optional[dict]:
    """Vasopressor load of the drugs running at the edge, or None if none is running.

    ``running``: ``(label, rate, unit)`` in clinical units (:func:`clinical_rate`).
    Returns ``total`` (mcg/kg/min), ``parts`` [(name, rate, unit)] and ``unconverted``,
    the vasopressors charted in a unit the formula does not take.
    """
    parts, unconverted, total = [], [], 0.0
    for label, rate, unit in running:
        name = drug_name(label)
        factor = NOREPINEPHRINE_EQUIVALENTS.get(name)
        if factor is None or _nan(rate):
            continue
        wanted = "units/min" if name == "Vasopressin" else "mcg/kg/min"
        if unit != wanted:
            unconverted.append(name)
            continue
        total += factor * float(rate)
        parts.append((name, float(rate), unit))
    if not parts and not unconverted:
        return None
    order = list(NOREPINEPHRINE_EQUIVALENTS)
    parts.sort(key=lambda p: (order.index(p[0]), -p[1]))
    return {"total": round(total, 3), "parts": parts, "unconverted": sorted(set(unconverted)),
            "formula": "Kotani et al. 2023"}


def _nan(value) -> bool:
    """Missing: None or NaN."""
    if value is None:
        return True
    try:
        return math.isnan(float(value))
    except (TypeError, ValueError):
        return False
