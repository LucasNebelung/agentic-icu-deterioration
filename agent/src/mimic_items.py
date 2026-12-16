"""
The CareVue / MetaVision concept map.

Why this module has to exist
----------------------------
MIMIC-III charts everything into one long table, ``CHARTEVENTS``, keyed by ``itemid`` - and the
database spans two clinical information systems that never shared a dictionary:

    CareVue      itemid < 220000     roughly 2001-2008
    MetaVision   itemid >= 220000    roughly 2008-2012

A heart rate is ``211`` in one era and ``220045`` in the other, and no row says
so.  In the demo the two eras are almost exactly half the data each - 59
CareVue stays and 77 MetaVision, 773 and 906 distinct charted itemids
respectively - so a port that handles only one of them silently loses half the
cohort while appearing to work.

That is the single largest portability hazard in this port, and it is invisible
at the level the agent sees: a tool that knows only ``220045`` returns "no heart
rate recorded" for a CareVue patient, which reads exactly like a documentation
gap. The same absence can also be a *bug*, so the map is kept in one place and
:func:`concept_coverage` reports which concepts actually resolved for a stay.

What the map is grounded in
---------------------------
The itemid sets below are the published MIMIC-III concept definitions (the
``mimic-code`` reference set), not a list mined from the 100 demo patients.
That is deliberate: a map mined from the demo would fit 100 patients and break
on the full database. :func:`concept_coverage` reports which of them resolve for a stay.

Unit handling
-------------
CareVue and MetaVision also disagree on units, and the disagreement is not
recorded consistently in ``valueuom``.  Temperature is the worst case: ``678``
(F), ``676`` (C), ``677`` (C, calculated), ``679`` (F, calculated), ``223761``
(F) and ``223762`` (C) all mean "temperature".  :data:`CONCEPTS` therefore
carries an explicit per-itemid conversion rather than trusting ``valueuom``, and
:func:`normalise` applies it.  Weight has the same problem in pounds.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Literal, Optional

import pandas as pd

#: The itemid at which MetaVision begins.  Nothing in MIMIC-III states this in a
#: column; it is a property of how the two dictionaries were allocated.
METAVISION_FLOOR = 220000


def era(itemid: int) -> str:
    return "metavision" if int(itemid) >= METAVISION_FLOOR else "carevue"


def _f_to_c(value: float) -> float:
    return (value - 32.0) * 5.0 / 9.0


def _lb_to_kg(value: float) -> float:
    return value * 0.45359237


def _inch_to_cm(value: float) -> float:
    return value * 2.54


#: Where a number comes from, which is not the same question as what it means.
#:
#: The distinction exists because a model trained to predict deterioration from
#: the ICU chart can learn the *clinician* rather than the patient. A GCS is a
#: human rating; a rising set FiO2 is a doctor who is already worried; even a
#: heart rate is charted at a moment a nurse chose. Separating these lets a
#: feature set be built from what a machine measured, and lets the leakier
#: classes be added back deliberately as an ablation rather than by accident.
#:
#: ``device``
#:     A monitor or analyser produced the number. No human judged its value and
#:     no human chose the moment - the monitor was already running.
#:     HR, SpO2, arterial pressures, CVP, measured ventilator pressures.
#:
#: ``device_human_timed``
#:     The value is a device reading, but a human decided when to take it. A
#:     cuff pressure, a fingerstick glucose, a weight. The *value* is objective;
#:     the *timing* carries clinical suspicion, and the timing is a feature
#:     whether you want it to be or not.
#:
#: ``clinician_set``
#:     Not an observation at all - a therapy a clinician chose. Set FiO2, set
#:     PEEP, set tidal volume, ventilator mode, oxygen delivery device. These
#:     are the leakiest thing in the vitals block for a respiratory-failure
#:     task: FiO2 going up *is* the clinician's judgement that the patient is
#:     failing, several hours before any label.
#:
#: ``human_judgement``
#:     A person observed and rated. GCS components, pain and sedation scores,
#:     heart rhythm (someone read the strip and named it), and every bedside
#:     examination finding.
Provenance = Literal["device", "device_human_timed", "clinician_set", "human_judgement"]


@dataclass(frozen=True)
class Concept:
    """One clinical concept and every itemid that expresses it.

    ``convert`` maps the raw ``valuenum`` of a specific itemid onto the
    concept's canonical unit.  Anything not listed is assumed already canonical.

    ``provenance`` records who or what produced the number - see
    :data:`Provenance`.  It defaults to ``human_judgement`` deliberately: a
    concept nobody has classified should not silently end up in a
    device-derived feature set.
    """

    name: str
    unit: str
    itemids: tuple[int, ...]
    convert: dict[int, Callable[[float], float]] = field(default_factory=dict)
    #: Physiologically impossible values are charting errors, not findings.
    #: MIMIC-III has plenty: a systolic pressure of 2222221.7 appears in the
    #: demo's first two CHARTEVENTS rows.
    valid_range: Optional[tuple[float, float]] = None
    #: Free-text concepts (rhythm, airway) have no numeric value at all.
    textual: bool = False
    provenance: Provenance = "human_judgement"
    #: Is this captured on a standing basis once the patient is connected, or
    #: did someone have to decide to obtain *this particular value*?
    #:
    #: This is the inclusion test for a model feature, and it is not the same
    #: question as :data:`provenance`. Provenance asks what produced the number.
    #: This asks whether a human decision stands behind its existence. A blood
    #: glucose is produced by a machine and is still an ordered test: somebody
    #: looked at the patient and decided to check. "How recently was a glucose
    #: charted" therefore measures clinical concern, not the patient - and it
    #: was the fourth strongest feature in the first ARF model, which is exactly
    #: the shortcut this flag exists to close.
    #:
    #: Defaults to False: a concept nobody has classified should not silently
    #: end up in a feature set that claims to use only what streams anyway.
    continuous: bool = False


# --------------------------------------------------------------------------
# Vital signs
# --------------------------------------------------------------------------

#: Note on the lower bounds.  Heart rate, every blood pressure and oxygen
#: saturation start at 1, not 0.  A charted zero on those channels is the
#: monitor's no-signal code - a lead off, a damped line, a probe on the bed -
#: and not a measurement of a patient whose other channels are still charting.
#: It is the same reason :data:`mimic_waveforms.SIGNAL_VALID_RANGES` exists.
#: The rows are rare (0.04-0.4%) but a zero is the most extreme value the
#: channel can take, so it lands in every ``min`` and every slope it touches.
#:
#: PEEP, oxygen flow, tidal volume, CVP and mean airway pressure keep their zero
#: on purpose: ZEEP, room air, a disconnect and a zero central pressure are all
#: real.  So is a respiratory rate of zero - apnoea is the strongest respiratory
#: failure signal there is, so those rows stay in even though some are artifact.
#: The invasive arterial family carries two MetaVision itemid sets for one measurement:
#: 220050-52 ("Arterial Blood Pressure ...", Hemodynamics) and 225309/10/12 ("ART BP ...",
#: filed under Routine Vital Signs). The second was missing until 2026-09-23 - 276 stays had
#: no invasive pressure at all and 1,413 lost part of it. oracle's extract already read both.
VITAL_CONCEPTS: tuple[Concept, ...] = (
    Concept("Heart rate", "bpm", (211, 220045), valid_range=(1, 300), continuous=True, provenance="device"),
    Concept(
        "Systolic blood pressure (arterial)", "mmHg",
        (51, 6701, 220050, 225309), valid_range=(1, 300),
     continuous=True, provenance="device"),
    Concept(
        "Diastolic blood pressure (arterial)", "mmHg",
        (8368, 8555, 220051, 225310), valid_range=(1, 200),
     continuous=True, provenance="device"),
    Concept(
        "Mean arterial pressure (arterial)", "mmHg",
        (52, 6702, 220052, 225312), valid_range=(1, 250),
     continuous=True, provenance="device"),
    Concept(
        "Systolic blood pressure (non-invasive)", "mmHg",
        (455, 220179), valid_range=(1, 300),
     continuous=True, provenance="device_human_timed"),
    Concept(
        "Diastolic blood pressure (non-invasive)", "mmHg",
        (8441, 220180), valid_range=(1, 200),
     continuous=True, provenance="device_human_timed"),
    Concept(
        "Mean arterial pressure (non-invasive)", "mmHg",
        (456, 220181), valid_range=(1, 250),
     continuous=True, provenance="device_human_timed"),
    Concept("Respiratory rate", "breaths/min", (618, 615, 220210, 224690), valid_range=(0, 80), continuous=True, provenance="device"),
    Concept("Oxygen saturation", "%", (646, 220277), valid_range=(1, 100), continuous=True, provenance="device"),
    Concept(
        "Temperature", "degC",
        (676, 677, 678, 679, 223761, 223762),
        convert={678: _f_to_c, 679: _f_to_c, 223761: _f_to_c},
        valid_range=(20, 45),
     continuous=True, provenance="device_human_timed"),
    Concept(
        "Blood glucose", "mg/dL",
        (807, 811, 1529, 3745, 3744, 225664, 220621, 226537),
        valid_range=(0, 2000),
     provenance="device_human_timed"),
    Concept("Central venous pressure", "mmHg", (113, 220074), valid_range=(-10, 60), continuous=True, provenance="device"),
    Concept("Cardiac output", "L/min", (89, 90, 220088), valid_range=(0, 20), provenance="device_human_timed"),
    Concept("Heart rhythm", "", (212, 220048), textual=True, provenance="human_judgement"),
)

#: Glasgow Coma Scale, kept separate because the eras disagree on structure as
#: well as on itemid: CareVue charts a precomputed total (198) *and* the three
#: components; MetaVision charts only the components.  The total is therefore
#: reconstructed rather than read, except where 198 is present.
#: The verbal response of a patient with an artificial airway as charted: MetaVision "No Response-ETT", CareVue
#: "1.0 ET/Trach". MIMIC scores it 1, so the total falls by four points at intubation and rises at extubation; the
#: bedside writes "VT" and a total "11T", and so do the agent's Vitals since 2026-12-07 (fresh review).
INTUBATED_VERBAL = r"(?i)ETT|ET/Trach"

GCS_CONCEPTS: tuple[Concept, ...] = (
    Concept("GCS eye opening", "", (184, 220739), valid_range=(1, 4), provenance="human_judgement"),
    Concept("GCS verbal response", "", (723, 223900), valid_range=(1, 5), provenance="human_judgement"),
    Concept("GCS motor response", "", (454, 223901), valid_range=(1, 6), provenance="human_judgement"),
    Concept("GCS total", "", (198,), valid_range=(3, 15), provenance="human_judgement"),
)

#: Body habitus.  Charted once or twice per stay, so it belongs with the static
#: record rather than with the trajectory.
ANTHROPOMETRIC_CONCEPTS: tuple[Concept, ...] = (
    Concept(
        "Weight", "kg",
        (762, 763, 3580, 3581, 3693, 226512, 226531, 224639),
        convert={226531: _lb_to_kg, 3581: _lb_to_kg},
        valid_range=(20, 400),
     provenance="device_human_timed"),
    Concept(
        "Height", "cm",
        (920, 1394, 3485, 3486, 226707, 226730),
        convert={920: _inch_to_cm, 1394: _inch_to_cm, 3486: _inch_to_cm, 226707: _inch_to_cm},
        valid_range=(50, 250),
     provenance="device_human_timed"),
)

# --------------------------------------------------------------------------
# Respiratory support
# --------------------------------------------------------------------------

RESPIRATORY_CONCEPTS: tuple[Concept, ...] = (
    Concept("FiO2", "%", (190, 3420, 3422, 223835, 226754), valid_range=(0, 100), continuous=True, provenance="clinician_set"),
    Concept("PEEP", "cmH2O", (505, 506, 220339, 224700), valid_range=(0, 40), continuous=True, provenance="clinician_set"),
    Concept("Tidal volume (set)", "mL", (683, 224684), valid_range=(0, 2000), continuous=True, provenance="clinician_set"),
    Concept("Tidal volume (observed)", "mL", (682, 224685), valid_range=(0, 2000), continuous=True, provenance="device"),
    Concept("Peak inspiratory pressure", "cmH2O", (535, 224695), valid_range=(0, 100), continuous=True, provenance="device"),
    Concept("Mean airway pressure", "cmH2O", (444, 224697), valid_range=(0, 60), continuous=True, provenance="device"),
    Concept("Plateau pressure", "cmH2O", (543, 224696), valid_range=(0, 80), continuous=True, provenance="device"),
    Concept("Oxygen flow", "L/min", (470, 471, 223834, 227287), valid_range=(0, 70), provenance="clinician_set"),
    Concept("Ventilator mode", "", (720, 223849), textual=True, continuous=True, provenance="clinician_set"),
    Concept("Airway type", "", (40, 223838, 224832), textual=True, continuous=True, provenance="clinician_set"),
    Concept("O2 delivery device", "", (467, 468, 226732), textual=True, provenance="clinician_set"),
)

#: Presence of an artificial airway on mechanical ventilation.  Any of these
#: charted at all is evidence the patient is ventilated - the values differ by
#: era but the *existence* of the row does not.
VENTILATION_MARKER_ITEMIDS: tuple[int, ...] = (
    445, 448, 449, 450, 1340, 1486, 1600, 224687,   # minute volume
    639, 654, 681, 682, 683, 684, 224685, 224684, 224686,  # tidal volume
    218, 436, 535, 444, 224697, 224695, 224696,     # airway pressures
    221, 1, 1211, 1655, 2000, 226873, 224738, 224419, 224750, 227187,  # settings
    543, 5865, 5866, 224707, 224709, 224705, 224706,
    60, 437, 505, 506, 686, 220339, 224700,          # PEEP
    3459, 501, 502, 503, 224702,
    223849, 720,                                      # ventilator mode
)

#: MetaVision ``PROCEDUREEVENTS_MV`` markers.  These are dated *events*, which
#: is what makes them usable as outcome labels rather than only as state.
PROCEDURE_ITEMIDS = {
    "invasive ventilation": (225792,),
    "non-invasive ventilation": (225794,),
    "intubation": (224385,),
    "extubation": (227194,),
    "arterial line": (225752,),
    "central line": (224263, 224264, 224267, 224268, 224269, 224270),
    "dialysis": (225802, 225803, 225805, 224270, 225809, 225955, 225441, 225436),
    "cardiac arrest": (225466,),
    "chest x-ray": (225459,),
    "ct scan": (221214,),
    "ultrasound": (221217,),
    "echocardiogram": (225432,),
    "eeg": (221223,),
    "bronchoscopy": (225400,),
    "endoscopy": (225439,),
}

#: MetaVision's airway events (``PROCEDUREEVENTS_MV``, category 1-Intubation/Extubation), each a one-minute entry, as
#: RespiratorySupport's course names them (2026-12-07). 227194 is the regular extubation; the two unplanned ones are
#: items of their own.
AIRWAY_EVENT_ITEMIDS: dict[int, str] = {
    224385: "intubated",
    227194: "extubated",
    225468: "unplanned extubation (patient-initiated)",
    225477: "unplanned extubation (not patient-initiated)",
    225448: "tracheostomy (percutaneous)",
    226237: "tracheostomy (open)",
}
INTUBATION_ITEMIDS: tuple[int, ...] = (224385,)
EXTUBATION_ITEMIDS: tuple[int, ...] = (227194, 225468, 225477)
TRACHEOSTOMY_ITEMIDS: tuple[int, ...] = (225448, 226237)

# --------------------------------------------------------------------------
# Fluids and drugs
# --------------------------------------------------------------------------

#: Urine output, both eras.  ``OUTPUTEVENTS``.
URINE_OUTPUT_ITEMIDS: tuple[int, ...] = (
    40055, 43175, 40069, 40094, 40715, 40473, 40085, 40057, 40056, 40405,
    40428, 40086, 40096, 40651,
    226559, 226560, 226561, 226584, 226563, 226564, 226565, 226567, 226557,
    226558, 227488, 227489,
)

#: Vasopressors and inotropes.  ``INPUTEVENTS_CV`` / ``INPUTEVENTS_MV``.
#: The label is the drug, not the class, because the forecast target is
#: "vasopressor requirement" and dobutamine alone should not satisfy it.
VASOPRESSOR_ITEMIDS: dict[str, tuple[int, ...]] = {
    "norepinephrine": (30047, 30120, 221906),
    "epinephrine": (30044, 30119, 30309, 221289),
    "dopamine": (30043, 30307, 221662),
    "phenylephrine": (30127, 30128, 221749),
    "vasopressin": (30051, 222315),
    "dobutamine": (30042, 30306, 221653),
    "milrinone": (30125, 221986),
}

#: Drugs whose presence marks circulatory failure.  Dobutamine and milrinone are
#: inotropes and are excluded: they are given for a failing pump, not for
#: vasodilatory shock, and lumping them in inflates the label.
PRESSOR_ONLY = ("norepinephrine", "epinephrine", "dopamine", "phenylephrine", "vasopressin")

#: Blood products.  ``INPUTEVENTS_CV`` / ``INPUTEVENTS_MV``.
BLOOD_PRODUCT_ITEMIDS: dict[str, tuple[int, ...]] = {
    "packed red cells": (30001, 30104, 225168, 226368, 227070),
    "fresh frozen plasma": (30005, 30103, 220970, 226367),
    "platelets": (30006, 30105, 225170, 226369),
    "cryoprecipitate": (30007, 225171),
}

#: Renal replacement *in progress*.  Split by table because the two eras record
#: it in different places entirely - CareVue only ever leaves a chart trace.
#:
#: Three families are deliberately excluded, each for a reason that cost a
#: wrong prevalence to find:
#:
#: * ``225126 Dialysis patient`` is a chronic-history checkbox, not a session.
#:   It fires for 38 of the demo's 136 stays and would turn "already on
#:   dialysis at home" into "developed a need for dialysis in the ICU".  It is
#:   kept below as :data:`CHRONIC_DIALYSIS_ITEMIDS`, where it belongs: context.
#: * ``Dialysis Catheter *`` items (224270, 225323, 225725, 227357, 227753) are
#:   vascular access.  A catheter can be in for days before anything is run
#:   through it.
#: * ``456``, ``172`` and ``512`` were in an earlier draft of this list and are
#:   NBP Mean, Education Topic #2 and PVR respectively.  Together they inflated
#:   the RRT prevalence on the demo from 4% to 54%.  Nothing about the code
#:   noticed; only checking the itemids against ``D_ITEMS`` did.
RRT_CHART_ITEMIDS: tuple[int, ...] = (
    146, 147, 148, 149, 150, 151, 152,   # CareVue dialysis block
    227290, 226457, 226499,              # MetaVision CRRT mode + ultrafiltrate
)
RRT_OUTPUT_ITEMIDS: tuple[int, ...] = (40286, 226457, 227438)
RRT_PROCEDURE_ITEMIDS: tuple[int, ...] = (225802, 225803, 225805, 225809, 225955, 225441, 225436)

#: Chronic dialysis dependence, recorded as an admission checkbox.  Context for
#: the agent - a patient already on dialysis has a different renal forecast -
#: and never an outcome label.
CHRONIC_DIALYSIS_ITEMIDS: tuple[int, ...] = (225126,)


# --------------------------------------------------------------------------
# Lookup and normalisation
# --------------------------------------------------------------------------

ALL_CONCEPTS: tuple[Concept, ...] = (
    VITAL_CONCEPTS + GCS_CONCEPTS + ANTHROPOMETRIC_CONCEPTS + RESPIRATORY_CONCEPTS
)

#: itemid -> concept, built once.  Concept sets are disjoint by construction;
#: an overlap would mean two concepts claim the same itemid, which is a bug in
#: the map rather than a property of the data, so it is asserted here.
ITEM_TO_CONCEPT: dict[int, Concept] = {}
for _concept in ALL_CONCEPTS:
    for _itemid in _concept.itemids:
        if _itemid in ITEM_TO_CONCEPT and ITEM_TO_CONCEPT[_itemid] is not _concept:
            raise RuntimeError(
                f"itemid {_itemid} claimed by both {ITEM_TO_CONCEPT[_itemid].name!r} "
                f"and {_concept.name!r}"
            )
        ITEM_TO_CONCEPT[_itemid] = _concept


#: The inclusion test for a model feature is **was this being captured anyway,
#: or did a human have to decide to obtain this particular value** - which is
#: the ``continuous`` flag on each :class:`Concept`, not a provenance class.
#: The two questions cut differently and the difference is the point:
#:
#: * A blood glucose is produced by a machine (``device_human_timed``) and is
#:   still an ordered test. Out.
#: * A set PEEP is a clinician's decision (``clinician_set``) and the ventilator
#:   still reports it on every breath without anyone asking. In.
#:
#: Twenty of the thirty-one concepts qualify. The eleven that do not are the
#: four GCS components, heart rhythm, blood glucose, weight, height, cardiac
#: output, oxygen flow and oxygen delivery device.
#:
#: Two of those calls are arguable and both are recorded here rather than buried:
#:
#: **Non-invasive blood pressure is in.** A cuff cycling on a standing interval
#: is not a human ordering that reading. It matters: arterial pressure is
#: charted for 11% of the ARF cohort and non-invasive for 86%, so excluding it
#: would leave nine stays in ten with no blood pressure at all.
#:
#: **Oxygen flow and delivery device are out.** In this era a wall flowmeter
#: does not stream, and "nasal cannula, 4 L" is a nurse recording a therapy
#: decision. That costs real coverage - 55% of the ARF cohort - and it is the
#: feature closest to an ARF label defined by oxygen escalation, which is the
#: second reason to leave it out.
DEFAULT_FEATURE_PROVENANCE: tuple[Provenance, ...] = (
    "device", "device_human_timed", "clinician_set",
)


def concepts_continuous(include_ordered: bool = False) -> tuple[Concept, ...]:
    """Concepts captured on a standing basis, with no per-value human decision.

    This is the feature-selection API. ``include_ordered=True`` returns
    everything instead, for the ablation that prices what the rule costs.
    """
    if include_ordered:
        return ALL_CONCEPTS
    return tuple(c for c in ALL_CONCEPTS if c.continuous)


def itemids_continuous(include_ordered: bool = False) -> tuple[int, ...]:
    out: list[int] = []
    for concept in concepts_continuous(include_ordered):
        out.extend(concept.itemids)
    return tuple(sorted(set(out)))


def concepts_by_provenance(*provenances: Provenance) -> tuple[Concept, ...]:
    """Every concept produced the named way. No argument means everything."""
    if not provenances:
        return ALL_CONCEPTS
    wanted = set(provenances)
    return tuple(c for c in ALL_CONCEPTS if c.provenance in wanted)


def itemids_by_provenance(*provenances: Provenance) -> tuple[int, ...]:
    """Flat itemid list for a provenance class, both eras."""
    out: list[int] = []
    for concept in concepts_by_provenance(*provenances):
        out.extend(concept.itemids)
    return tuple(sorted(set(out)))


def provenance_report() -> pd.DataFrame:
    """The classification, as a table to put in a thesis appendix.

    Every concept the port can read, what produced it, and how many itemids it
    takes to express across the two eras. This is the auditable version of "we
    used only automatically monitored signals".
    """
    return pd.DataFrame(
        [
            {
                "concept": c.name,
                "provenance": c.provenance,
                "unit": c.unit,
                "continuous": c.continuous,
                "n_itemids": len(c.itemids),
                "carevue": sum(1 for i in c.itemids if i < METAVISION_FLOOR),
                "metavision": sum(1 for i in c.itemids if i >= METAVISION_FLOOR),
                "textual": c.textual,
            }
            for c in ALL_CONCEPTS
        ]
    ).sort_values(["continuous", "provenance", "concept"],
                  ascending=[False, True, True]).reset_index(drop=True)


def concept_for(itemid: int) -> Optional[Concept]:
    return ITEM_TO_CONCEPT.get(int(itemid))


def itemids_for(*names: str) -> tuple[int, ...]:
    """Every itemid expressing any of the named concepts, both eras."""
    wanted = {n.casefold() for n in names}
    out: list[int] = []
    for concept in ALL_CONCEPTS:
        if concept.name.casefold() in wanted:
            out.extend(concept.itemids)
    return tuple(out)


def normalise(frame: pd.DataFrame, itemid_col: str = "itemid") -> pd.DataFrame:
    """Attach concept names and canonical values to a slice of ``CHARTEVENTS``.

    Adds ``concept``, ``concept_unit``, ``value_canonical`` and ``era``.  Rows
    whose itemid is not in the map keep their raw value and get ``concept =
    None``, so a caller can still show them - the map is a lens, not a filter.

    Out-of-range values are set to ``NaN`` rather than dropped, so the row still
    documents that a measurement was attempted.
    """
    if frame is None or frame.empty:
        return pd.DataFrame() if frame is None else frame.copy()

    out = frame.copy()
    out["era"] = out[itemid_col].map(era)
    out["concept"] = out[itemid_col].map(
        lambda i: (c.name if (c := concept_for(i)) else None)
    )
    out["concept_unit"] = out[itemid_col].map(
        lambda i: (c.unit if (c := concept_for(i)) else None)
    )

    raw = pd.to_numeric(out.get("valuenum"), errors="coerce")
    canonical = raw.copy()
    for idx, itemid in out[itemid_col].items():
        concept = concept_for(itemid)
        if concept is None:
            continue
        value = raw.get(idx)
        if value is None or pd.isna(value):
            continue
        converter = concept.convert.get(int(itemid))
        if converter is not None:
            value = converter(value)
        if concept.valid_range is not None:
            lo, hi = concept.valid_range
            if not (lo <= value <= hi):
                value = float("nan")
        canonical.at[idx] = value
    out["value_canonical"] = canonical
    return out


def concept_coverage(frame: pd.DataFrame, itemid_col: str = "itemid") -> pd.DataFrame:
    """Which mapped concepts a chart slice actually resolves.

    The point of reporting this per stay is the CareVue/MetaVision seam: an
    empty ``Temperature`` on a CareVue patient means one of two very different
    things, and only this table distinguishes them.
    """
    if frame is None or frame.empty:
        return pd.DataFrame(columns=["concept", "era", "n", "itemids"])
    tagged = normalise(frame, itemid_col)
    resolved = tagged.dropna(subset=["concept"])
    if resolved.empty:
        return pd.DataFrame(columns=["concept", "era", "n", "itemids"])
    grouped = (
        resolved.groupby(["concept", "era"])
        .agg(n=(itemid_col, "size"), itemids=(itemid_col, lambda s: sorted(set(s))))
        .reset_index()
    )
    return grouped.sort_values(["concept", "era"])


# --------------------------------------------------------------------------
# Laboratory reference ranges
# --------------------------------------------------------------------------
#
# 2026-09-16: a result is shown with its reference range and whether it is too
# high or low, as physicians read results. MIMIC-III ships no reference
# range - LABEVENTS carries only the lab's own ``flag`` ("abnormal", "delta"),
# which says a value is outside a range it does not print.
#
# The ranges come from MIMIC-IV's ``labevents``, which is the same hospital
# laboratory with the same assays: see :mod:`mimic_lab_reference`.
from mimic_lab_reference import LAB_REFERENCE


def reference_range(label: str, fluid: Optional[str] = None,
                    sex: Optional[str] = None) -> Optional[tuple[float, float]]:
    """The laboratory's reference range for an analyte, or ``None``.

    Where a range differs by sex and the sex is unknown, the widest of the two is
    returned, so nothing is called abnormal that either range would call normal.

    Lab-reported only (2026-09-23): a non-blood specimen gets its own range or
    none. Until then a urine or pleural analyte without a range of its own borrowed the
    blood one - a range the laboratory never reported for that specimen.
    """
    name = str(label or "").casefold().strip()
    fluid_name = str(fluid or "").casefold().strip()
    entry = LAB_REFERENCE.get(name if fluid_name in ("", "blood") else f"{name}|{fluid_name}")
    if entry is None:
        return None
    if isinstance(entry, dict):
        initial = str(sex or "").upper()[:1]
        if initial in entry:
            return entry[initial]
        lows = [low for low, _ in entry.values()]
        highs = [high for _, high in entry.values()]
        return (min(lows), max(highs))
    return entry
