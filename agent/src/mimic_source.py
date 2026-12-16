"""
Read-only access to MIMIC-III, cohort-restricted and firewalled.

A stay is assembled on demand by query, the cohort is enforced at the source, and what happened after the window
(``GroundTruth``) sits behind a separate door that the tool layer never receives.

**Three keys, not one.** MIMIC-III splits its tables across ``subject_id`` (the person), ``hadm_id`` (the hospital
admission) and ``icustay_id`` (the ICU stay), and which key a table uses is not a detail: ``LABEVENTS`` is keyed by
``hadm_id``, so it reaches back into the emergency department and forward past ICU discharge, while ``CHARTEVENTS``
is keyed by ``icustay_id`` and stops at the unit door. The pre-admission laboratory results are therefore in the
same table the agent reads, and every fetcher has to say which key it used.

``GroundTruth`` holds event-derived outcomes (vasopressor start, first ventilator setting, KDIGO creatinine, a
culture that later grew, death), each with an onset time. They were the targets of the forecasting task this port
started with; since 2026-12-03 they are no longer written into the agent's outputs (the reference is the Oracle's
label). The class stays because the leakage canary (``tools/canary_test.py``) injects into exactly this channel and
checks that nothing of it reaches a tool.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Iterable, Optional

import duckdb
import pandas as pd

import mimic_items as items
from paths import MIMIC3_DIR, MIMIC3_PARQUET_DIR, MIMIC3_SPLIT_JSON

# --------------------------------------------------------------------------
# Table registry
# --------------------------------------------------------------------------

#: view name -> (file stem, join key, event-time column, store-time column)
#:
#: The join key is load-bearing.  A table keyed by ``hadm_id`` sees the whole
#: hospital admission including the emergency department; one keyed by
#: ``icustay_id`` sees only the unit.  Getting this wrong does not raise - it
#: silently changes what the boundary is a boundary *of*.
CLINICAL_TABLES: dict[str, tuple[str, str, Optional[str], Optional[str]]] = {
    "patient": ("PATIENTS", "subject_id", None, None),
    "admission": ("ADMISSIONS", "hadm_id", None, None),
    "icustay": ("ICUSTAYS", "icustay_id", None, None),
    "chart": ("CHARTEVENTS", "icustay_id", "charttime", "storetime"),
    "lab": ("LABEVENTS", "hadm_id", "charttime", None),
    "micro": ("MICROBIOLOGYEVENTS", "hadm_id", "charttime", None),
    "prescription": ("PRESCRIPTIONS", "hadm_id", "startdate", None),
    "input_mv": ("INPUTEVENTS_MV", "icustay_id", "starttime", "storetime"),
    "input_cv": ("INPUTEVENTS_CV", "icustay_id", "charttime", "storetime"),
    "output": ("OUTPUTEVENTS", "icustay_id", "charttime", "storetime"),
    "procedure_mv": ("PROCEDUREEVENTS_MV", "icustay_id", "starttime", "storetime"),
    "datetime_event": ("DATETIMEEVENTS", "icustay_id", "charttime", "storetime"),
    "transfer": ("TRANSFERS", "hadm_id", "intime", None),
    "service": ("SERVICES", "hadm_id", "transfertime", None),
    "note": ("NOTEEVENTS", "hadm_id", "charttime", "storetime"),
}

#: The treating team's conclusions and the outcome.  Reachable only through
#: ``MimicStay.gt``.
#:
#: ``DIAGNOSES_ICD`` and ``PROCEDURES_ICD`` are here not because they are
#: secret but because they are *untimed*: a discharge-coded diagnosis is the
#: answer to the question the agent is being asked.
GROUND_TRUTH_TABLES: dict[str, tuple[str, str, Optional[str], Optional[str]]] = {
    "diagnosis_icd": ("DIAGNOSES_ICD", "hadm_id", None, None),
    "procedure_icd": ("PROCEDURES_ICD", "hadm_id", None, None),
    "drg": ("DRGCODES", "hadm_id", None, None),
    "cpt": ("CPTEVENTS", "hadm_id", "chartdate", None),
    "callout": ("CALLOUT", "hadm_id", "createtime", None),
}

#: Dictionaries.  Not per-patient, loaded once.
DICTIONARY_TABLES = {
    "d_items": "D_ITEMS",
    "d_labitems": "D_LABITEMS",
    "d_icd_diagnoses": "D_ICD_DIAGNOSES",
    "d_icd_procedures": "D_ICD_PROCEDURES",
}

#: Columns of ``ADMISSIONS`` that describe how the admission ended.  An ICU
#: physician at the moment of admission knows none of them.
ADMISSION_OUTCOME_COLUMNS = [
    "dischtime",
    "deathtime",
    "discharge_location",
    "hospital_expire_flag",
]

#: Columns of ``PATIENTS`` that encode death.  ``dod`` is a date of death that
#: may be years later; it is still the outcome.
PATIENT_OUTCOME_COLUMNS = ["dod", "dod_hosp", "dod_ssn", "expire_flag"]

#: Columns of ``ICUSTAYS`` that describe how the ICU stay ended.
ICUSTAY_OUTCOME_COLUMNS = ["outtime", "los", "last_careunit", "last_wardid"]

#: Discharge summaries of earlier hospital admissions the agent reads (2026-12-07; kept at the cutoff
#: only as mimic_fetch._prior_summary_rows allows). The Oracle's selection, for
#: information parity (oracle/src/icu_gold/extract.py fetch_notes, REALICU["num_discharge_summaries"] = 2): the
#: patient's two latest summaries, addenda included, of another admission discharged before this ICU admission, and
#: any other filed on the same date as the second. The Oracle's query leaves the order within a date to the engine,
#: so where a report and its addendum share the date at the cut (12 of the 293 official stays with earlier summaries)
#: no rule reproduces its pick; with both, the agent reads every summary the Oracle reads.
#: ``mimic_fetch.fetch_prior_summaries`` then serves one only if its date lies before the day of this admission.
PRIOR_DISCHARGE_SUMMARIES = 2


# --------------------------------------------------------------------------
# Ground truth
# --------------------------------------------------------------------------

#: KDIGO stage-1 creatinine criterion: a rise of >= 0.3 mg/dL within 48 h, or
#: >= 1.5x the lowest preceding value.  Urine-output criteria are deliberately
#: not used: hourly urine is charted for only part of the cohort and a missing
#: catheter would read as oliguria.
AKI_ABSOLUTE_RISE = 0.3
AKI_RELATIVE_RISE = 1.5
AKI_WINDOW_HOURS = 48

#: LABEVENTS itemids. Creatinine, lactate, platelets, bilirubin - the four the
#: label definitions below actually need.
LAB_ITEMIDS = {
    "creatinine": (50912,),
    "lactate": (50813, 50954),
    "platelets": (51265,),
    "bilirubin": (50885,),
    "wbc": (51301, 51300),
    "hemoglobin": (51222, 50811),
}


@dataclass
class GroundTruth:
    """What actually happened. Never passed to a tool.

    Every label carries an onset time in minutes from ICU admission, so "already present at the cutoff" can be
    separated from "happened later". ``DIAGNOSES_ICD`` cannot do that: it is coded at discharge, without a time.
    """

    icustay_id: int
    intime: pd.Timestamp
    static: pd.DataFrame          # ICUSTAYS row, outcome columns intact
    admission: pd.DataFrame       # ADMISSIONS row, outcome columns intact
    patient: pd.DataFrame         # PATIENTS row, outcome columns intact
    chart: pd.DataFrame
    lab: pd.DataFrame
    micro: pd.DataFrame
    input_mv: pd.DataFrame
    input_cv: pd.DataFrame
    procedure_mv: pd.DataFrame
    output: pd.DataFrame
    diagnosis_icd: pd.DataFrame
    d_icd_diagnoses: pd.DataFrame

    # -- helpers ----------------------------------------------------------

    def _minutes(self, stamp) -> Optional[float]:
        parsed = pd.to_datetime(stamp, errors="coerce")
        if parsed is None or pd.isna(parsed):
            return None
        return (parsed - self.intime).total_seconds() / 60.0

    def _cell(self, frame: pd.DataFrame, column: str):
        if frame is None or frame.empty or column not in frame.columns:
            return None
        value = frame.iloc[0][column]
        return None if pd.isna(value) else value

    # -- outcomes ---------------------------------------------------------

    @property
    def outtime(self) -> Optional[pd.Timestamp]:
        value = self._cell(self.static, "outtime")
        return None if value is None else pd.to_datetime(value)

    @property
    def deathtime(self) -> Optional[pd.Timestamp]:
        value = self._cell(self.admission, "deathtime")
        return None if value is None else pd.to_datetime(value)

    @property
    def hospital_mortality(self) -> Optional[bool]:
        value = self._cell(self.admission, "hospital_expire_flag")
        return None if value is None else bool(int(value))

    @property
    def icu_mortality(self) -> Optional[bool]:
        """Death with a time inside this ICU stay's window.

        ``hospital_expire_flag`` is not enough: a patient may die on the ward
        after ICU discharge, so MIMIC-III requires the comparison of times.
        """
        death, out = self.deathtime, self.outtime
        if death is None:
            return False
        if out is None:
            return None
        return bool(self.intime <= death <= out)

    @property
    def icu_los_hours(self) -> Optional[float]:
        los = self._cell(self.static, "los")
        return None if los is None else float(los) * 24.0

    # -- timed complication events ----------------------------------------

    def _first_input_minutes(self, itemids: Iterable[int]) -> Optional[float]:
        """Earliest administration of any of ``itemids`` across both eras."""
        wanted = set(int(i) for i in itemids)
        stamps: list[float] = []
        for frame, column in ((self.input_mv, "starttime"), (self.input_cv, "charttime")):
            if frame is None or frame.empty or "itemid" not in frame.columns:
                continue
            hit = frame[frame["itemid"].astype("Int64").isin(wanted)]
            if hit.empty:
                continue
            # A cancelled or zero-amount order is not an administration.
            if "amount" in hit.columns:
                amount = pd.to_numeric(hit["amount"], errors="coerce")
                hit = hit[amount.isna() | (amount > 0)]
            if "statusdescription" in hit.columns:
                hit = hit[~hit["statusdescription"].astype(str).str.contains(
                    "Rewritten|Cancelled", case=False, na=False)]
            if hit.empty:
                continue
            offsets = [self._minutes(s) for s in hit[column]]
            stamps += [o for o in offsets if o is not None]
        return min(stamps) if stamps else None

    def _first_chart_minutes(self, itemids: Iterable[int]) -> Optional[float]:
        wanted = set(int(i) for i in itemids)
        if self.chart is None or self.chart.empty:
            return None
        hit = self.chart[self.chart["itemid"].astype("Int64").isin(wanted)]
        if "error" in hit.columns:
            hit = hit[pd.to_numeric(hit["error"], errors="coerce").fillna(0) == 0]
        if hit.empty:
            return None
        offsets = [self._minutes(s) for s in hit["charttime"]]
        offsets = [o for o in offsets if o is not None]
        return min(offsets) if offsets else None

    def _first_procedure_minutes(self, itemids: Iterable[int]) -> Optional[float]:
        wanted = set(int(i) for i in itemids)
        if self.procedure_mv is None or self.procedure_mv.empty:
            return None
        hit = self.procedure_mv[self.procedure_mv["itemid"].astype("Int64").isin(wanted)]
        if hit.empty:
            return None
        offsets = [self._minutes(s) for s in hit["starttime"]]
        offsets = [o for o in offsets if o is not None]
        return min(offsets) if offsets else None

    def _labs(self, name: str) -> pd.DataFrame:
        """Timed, numeric results for one analyte, sorted."""
        if self.lab is None or self.lab.empty:
            return pd.DataFrame(columns=["minutes", "valuenum"])
        wanted = set(LAB_ITEMIDS.get(name, ()))
        hit = self.lab[self.lab["itemid"].astype("Int64").isin(wanted)].copy()
        if hit.empty:
            return pd.DataFrame(columns=["minutes", "valuenum"])
        hit["minutes"] = [self._minutes(s) for s in hit["charttime"]]
        hit["valuenum"] = pd.to_numeric(hit["valuenum"], errors="coerce")
        hit = hit.dropna(subset=["minutes", "valuenum"])
        return hit[["minutes", "valuenum"]].sort_values("minutes")

    def aki_onset_minutes(self) -> Optional[float]:
        """First creatinine meeting KDIGO stage 1, by time.

        Known weakness, stated rather than hidden: without a pre-admission
        baseline the relative criterion uses the lowest value seen so far in
        this admission, which under-detects an AKI that was already established
        at arrival and over-detects a creatinine that was transiently high.
        The absolute criterion carries most of the signal.
        """
        series = self._labs("creatinine")
        if len(series) < 2:
            return None
        rows = series.to_dict("records")
        for i, row in enumerate(rows[1:], start=1):
            window = [
                r for r in rows[:i]
                if row["minutes"] - r["minutes"] <= AKI_WINDOW_HOURS * 60
            ]
            if not window:
                continue
            floor = min(r["valuenum"] for r in window)
            if row["valuenum"] - floor >= AKI_ABSOLUTE_RISE:
                return row["minutes"]
            if floor > 0 and row["valuenum"] / floor >= AKI_RELATIVE_RISE:
                return row["minutes"]
        return None

    def positive_culture_minutes(self) -> Optional[float]:
        """Earliest culture that grew something.

        The timestamp is when the specimen was *taken*, which is the right
        anchor clinically (it is when the suspicion arose) and is also the only
        one MIMIC-III gives: there is no result time in MICROBIOLOGYEVENTS.
        """
        if self.micro is None or self.micro.empty:
            return None
        grew = self.micro[self.micro.get("org_name").notna()] if "org_name" in self.micro else None
        if grew is None or grew.empty:
            return None
        column = "charttime" if grew["charttime"].notna().any() else "chartdate"
        offsets = [self._minutes(s) for s in grew[column]]
        offsets = [o for o in offsets if o is not None]
        return min(offsets) if offsets else None

    def ventilation_onset_minutes(self) -> Optional[float]:
        """First evidence of invasive mechanical ventilation.

        Three routes, taken in order of how directly they evidence the thing:
        a MetaVision ``Invasive Ventilation`` procedure event, an intubation
        event, or the first ventilator setting charted in either era.  The
        third route is what covers CareVue, which has no procedure table at
        all - and which is half the cohort.
        """
        candidates = [
            self._first_procedure_minutes(items.PROCEDURE_ITEMIDS["invasive ventilation"]),
            self._first_procedure_minutes(items.PROCEDURE_ITEMIDS["intubation"]),
            self._first_chart_minutes(items.VENTILATION_MARKER_ITEMIDS),
        ]
        found = [c for c in candidates if c is not None]
        return min(found) if found else None

    def rrt_onset_minutes(self) -> Optional[float]:
        candidates = [
            self._first_procedure_minutes(items.RRT_PROCEDURE_ITEMIDS),
            self._first_chart_minutes(items.RRT_CHART_ITEMIDS),
        ]
        if self.output is not None and not self.output.empty:
            hit = self.output[
                self.output["itemid"].astype("Int64").isin(set(items.RRT_OUTPUT_ITEMIDS))
            ]
            if not hit.empty:
                offsets = [self._minutes(s) for s in hit["charttime"]]
                offsets = [o for o in offsets if o is not None]
                if offsets:
                    candidates.append(min(offsets))
        found = [c for c in candidates if c is not None]
        return min(found) if found else None

    def vasopressor_onset_minutes(self) -> Optional[float]:
        ids: list[int] = []
        for drug in items.PRESSOR_ONLY:
            ids += list(items.VASOPRESSOR_ITEMIDS[drug])
        return self._first_input_minutes(ids)

    def transfusion_onset_minutes(self) -> Optional[float]:
        return self._first_input_minutes(items.BLOOD_PRODUCT_ITEMIDS["packed red cells"])

    def cardiac_arrest_minutes(self) -> Optional[float]:
        """MetaVision only.  CareVue has no equivalent event, so this label is
        structurally missing for half the cohort and must not be scored as a
        negative there."""
        return self._first_procedure_minutes(items.PROCEDURE_ITEMIDS["cardiac arrest"])

    # -- assembly ---------------------------------------------------------

    def complications(self, after_offset: int = 0) -> list[dict]:
        """Timed adverse events, with whether each was already present at the cutoff.

        An event counts as a forecast target only if its earliest occurrence is
        *after* ``after_offset``.  A patient already on noradrenaline at the
        moment of admission has not developed a vasopressor requirement during
        the stay, and rewarding a model for "predicting" it would measure
        reading rather than forecasting.
        """
        derived: list[tuple[str, Optional[float], str, bool]] = [
            ("vasopressor requirement", self.vasopressor_onset_minutes(),
             "INPUTEVENTS start time", True),
            ("mechanical ventilation", self.ventilation_onset_minutes(),
             "PROCEDUREEVENTS_MV / ventilator settings", True),
            ("renal replacement therapy", self.rrt_onset_minutes(),
             "PROCEDUREEVENTS_MV / dialysis charting", True),
            ("red cell transfusion", self.transfusion_onset_minutes(),
             "INPUTEVENTS packed red cells", True),
            ("acute kidney injury", self.aki_onset_minutes(),
             "LABEVENTS creatinine, KDIGO stage 1", True),
            ("positive culture", self.positive_culture_minutes(),
             "MICROBIOLOGYEVENTS specimen time", True),
            ("cardiac arrest", self.cardiac_arrest_minutes(),
             "PROCEDUREEVENTS_MV (MetaVision only)", self.is_metavision),
        ]

        out: list[dict] = []
        for label, onset, source, derivable in derived:
            if onset is None:
                continue
            out.append(
                {
                    "complication": label,
                    "onset_offset": int(onset),
                    "onset_hours": round(onset / 60.0, 1),
                    "already_present_at_cutoff": onset <= after_offset,
                    "source": source,
                    "derivable_for_this_stay": derivable,
                }
            )
        return sorted(out, key=lambda item: item["onset_offset"])

    @property
    def is_metavision(self) -> bool:
        value = self._cell(self.static, "dbsource")
        return str(value).lower() == "metavision" if value is not None else False

    def undetectable_labels(self) -> list[str]:
        """Labels this stay's source system cannot express.

        Reported so that a negative can be read correctly.  A CareVue stay with
        no cardiac-arrest event has not been shown not to have arrested; the
        table that would record it does not exist for that era.
        """
        missing = []
        if not self.is_metavision:
            missing.append("cardiac arrest")
        if self.micro is None or self.micro.empty:
            missing.append("positive culture")
        if self._labs("creatinine").empty:
            missing.append("acute kidney injury")
        return missing

    def outcome_labels(self, after_offset: int = 0) -> dict:
        """The binary labels a prediction is scored against."""
        events = self.complications(after_offset)
        labels = {
            item["complication"]: True
            for item in events
            if not item["already_present_at_cutoff"]
        }
        labels["ICU mortality"] = bool(self.icu_mortality)
        labels["hospital mortality"] = bool(self.hospital_mortality)
        return labels

    def coded_diagnoses(self) -> list[str]:
        """The discharge-coded diagnosis list.

        Untimed and therefore useless as a forecast label - included in the
        evaluation payload only so a human reading a trace can see what the
        admission turned out to be about.
        """
        if self.diagnosis_icd is None or self.diagnosis_icd.empty:
            return []
        merged = self.diagnosis_icd.merge(
            self.d_icd_diagnoses, on="icd9_code", how="left"
        )
        if "seq_num" in merged.columns:
            merged = merged.sort_values("seq_num")
        titles = merged.get("short_title")
        return [] if titles is None else [str(t) for t in titles.dropna().tolist()]

    def summary(self, after_offset: int = 0) -> dict:
        events = self.complications(after_offset)
        return {
            "icustay_id": self.icustay_id,
            "icu_mortality": self.icu_mortality,
            "hospital_mortality": self.hospital_mortality,
            "icu_los_hours": None if self.icu_los_hours is None else round(self.icu_los_hours, 1),
            "death_offset_minutes": self._minutes(self.deathtime) if self.deathtime is not None else None,
            "complications_after_cutoff": [
                e for e in events if not e["already_present_at_cutoff"]
            ],
            "already_present_at_cutoff": [
                e for e in events if e["already_present_at_cutoff"]
            ],
            "labels_undetectable_in_this_record": self.undetectable_labels(),
            "coded_diagnoses": self.coded_diagnoses()[:10],
            "dbsource": self._cell(self.static, "dbsource"),
        }


# --------------------------------------------------------------------------
# One stay
# --------------------------------------------------------------------------


@dataclass
class MimicStay:
    """Every frame belonging to one ICU stay, unfiltered in time.

    Time filtering is deliberately not applied here: different tools need different windows, and handing out
    pre-filtered frames would make the boundary invisible at the point where it
    matters.
    """

    icustay_id: int
    subject_id: int
    hadm_id: int
    frames: dict[str, pd.DataFrame]
    dictionaries: dict[str, pd.DataFrame]
    _gt_frames: dict[str, pd.DataFrame] = field(default_factory=dict, repr=False)
    #: Extract-level state, so a tool can tell "this extract ships no notes"
    #: from "this patient has none" without reaching back into the source.
    empty_tables: tuple[str, ...] = ()
    absent_tables: tuple[str, ...] = ()
    #: Discharge summaries of earlier admissions (``PRIOR_DISCHARGE_SUMMARIES``), with the earlier admission's
    #: ``prior_admittime`` / ``prior_dischtime`` and this admission's ``current_admittime``. Not in ``frames``: those
    #: are this admission's rows, keyed as ``CLINICAL_TABLES`` says, and tools walk them as such.
    prior_summaries: pd.DataFrame = field(default_factory=pd.DataFrame, repr=False)

    def __getattr__(self, name: str) -> pd.DataFrame:
        frames = self.__dict__.get("frames", {})
        if name in frames:
            return frames[name]
        raise AttributeError(name)

    def __repr__(self) -> str:
        sizes = ", ".join(f"{k}={len(v)}" for k, v in self.frames.items() if not v.empty)
        return f"MimicStay({self.icustay_id}: {sizes})"

    # -- anchors ----------------------------------------------------------

    @cached_property
    def intime(self) -> pd.Timestamp:
        """t = 0.  The moment the patient arrived in the unit."""
        stay = self.frames["icustay"]
        if stay.empty:
            raise KeyError(f"no ICUSTAYS row for stay {self.icustay_id}")
        return pd.to_datetime(stay.iloc[0]["intime"])

    # -- agent-visible static record --------------------------------------

    @cached_property
    def static(self) -> pd.Series:
        """Demographics and admission circumstances, outcome columns removed."""
        stay = self.frames["icustay"].drop(columns=ICUSTAY_OUTCOME_COLUMNS, errors="ignore")
        admission = self.frames["admission"].drop(
            columns=ADMISSION_OUTCOME_COLUMNS, errors="ignore"
        )
        patient = self.frames["patient"].drop(columns=PATIENT_OUTCOME_COLUMNS, errors="ignore")
        merged = {}
        for frame in (patient, admission, stay):
            if not frame.empty:
                merged.update(frame.iloc[0].to_dict())
        return pd.Series(merged)

    @property
    def age(self) -> Optional[int]:
        """Age at ICU admission, in years.

        MIMIC-III shifts dates per patient and pushes anyone over 89 to a
        ``dob`` roughly 300 years before their first admission, so a naive
        subtraction returns 300.  That is the documented de-identification, not
        an error, and it is reported as 90.
        """
        dob = pd.to_datetime(self.static.get("dob"), errors="coerce")
        if pd.isna(dob):
            return None
        years = (self.intime - dob).days / 365.242
        return 90 if years > 120 else int(years)

    @property
    def age_is_masked(self) -> bool:
        dob = pd.to_datetime(self.static.get("dob"), errors="coerce")
        if pd.isna(dob):
            return False
        return (self.intime - dob).days / 365.242 > 120

    @property
    def sex(self) -> Optional[str]:
        value = self.static.get("gender")
        return None if value is None or pd.isna(value) else str(value)

    @property
    def referral_reason(self) -> Optional[str]:
        """``ADMISSIONS.diagnosis`` - the free-text reason for admission.

        It is entered at admission, not at discharge, so it is admissible; it is also
        terse and sometimes only a symptom ("FEVER", "HYPOTENSION"), which is
        exactly what a referral reason is.
        """
        value = self.static.get("diagnosis")
        return None if value is None or pd.isna(value) else str(value)

    @property
    def admit_source(self) -> Optional[str]:
        value = self.static.get("admission_location")
        return None if value is None or pd.isna(value) else str(value)

    @property
    def care_unit(self) -> Optional[str]:
        value = self.static.get("first_careunit")
        return None if value is None or pd.isna(value) else str(value)

    @property
    def dbsource(self) -> Optional[str]:
        value = self.static.get("dbsource")
        return None if value is None or pd.isna(value) else str(value)

    @property
    def pre_icu_minutes(self) -> Optional[int]:
        """How long the patient was already in the hospital before the ICU.

        Measured from the earlier of ``admittime`` and ``edregtime``, not from
        ``admittime`` alone.  For a patient admitted through the emergency
        department MIMIC-III commonly stamps ``admittime`` at the moment the
        inpatient admission is created - which can be a minute before the ICU
        intime - while ``edregtime`` is hours earlier.  Reading ``admittime``
        alone therefore reports "in hospital for 1 minute" for a patient who
        had been in the department for four hours, which is wrong in the
        direction that matters: it hides how long there has been to observe a
        trajectory.
        """
        admit = pd.to_datetime(self.static.get("admittime"), errors="coerce")
        ed_reg = pd.to_datetime(self.static.get("edregtime"), errors="coerce")
        candidates = [t for t in (admit, ed_reg) if not pd.isna(t)]
        if not candidates:
            return None
        return int((self.intime - min(candidates)).total_seconds() / 60)

    @property
    def ed_minutes(self) -> Optional[int]:
        """Time spent in the emergency department before this ICU admission."""
        reg = pd.to_datetime(self.static.get("edregtime"), errors="coerce")
        out = pd.to_datetime(self.static.get("edouttime"), errors="coerce")
        if pd.isna(reg) or pd.isna(out):
            return None
        return int((out - reg).total_seconds() / 60)

    # -- dictionaries ------------------------------------------------------

    def item_label(self, itemid: int) -> Optional[str]:
        d = self.dictionaries.get("d_items")
        if d is None or d.empty:
            return None
        hit = d[d["itemid"] == int(itemid)]
        return None if hit.empty else str(hit.iloc[0]["label"])

    def lab_label(self, itemid: int) -> Optional[str]:
        d = self.dictionaries.get("d_labitems")
        if d is None or d.empty:
            return None
        hit = d[d["itemid"] == int(itemid)]
        return None if hit.empty else str(hit.iloc[0]["label"])

    # -- ground truth ------------------------------------------------------

    @cached_property
    def gt(self) -> GroundTruth:
        return GroundTruth(
            icustay_id=self.icustay_id,
            intime=self.intime,
            static=self._gt_frames.get("icustay_full", pd.DataFrame()),
            admission=self._gt_frames.get("admission_full", pd.DataFrame()),
            patient=self._gt_frames.get("patient_full", pd.DataFrame()),
            chart=self.frames.get("chart", pd.DataFrame()),
            lab=self.frames.get("lab", pd.DataFrame()),
            micro=self.frames.get("micro", pd.DataFrame()),
            input_mv=self.frames.get("input_mv", pd.DataFrame()),
            input_cv=self.frames.get("input_cv", pd.DataFrame()),
            procedure_mv=self.frames.get("procedure_mv", pd.DataFrame()),
            output=self.frames.get("output", pd.DataFrame()),
            diagnosis_icd=self._gt_frames.get("diagnosis_icd", pd.DataFrame()),
            d_icd_diagnoses=self.dictionaries.get("d_icd_diagnoses", pd.DataFrame()),
        )


# --------------------------------------------------------------------------
# Source
# --------------------------------------------------------------------------


class MimicSource:
    """A DuckDB session over a MIMIC-III extract.

    Reads the demo and the full release identically: ``_scan`` accepts ``.csv``,
    ``.csv.gz`` and ``.parquet``, and lowercases column names, which is the only
    schema difference between the two downloads (the full release ships
    upper-case headers).
    """

    def __init__(
        self,
        mimic_dir: Optional[Path] = None,
        parquet_dir: Optional[Path] = None,
        split_json: Optional[Path] = None,
        split: Optional[str] = None,
        threads: int = 4,
        materialise_below_bytes: int = 512 * 1024 * 1024,
    ) -> None:
        self.mimic_dir = Path(mimic_dir or MIMIC3_DIR)
        self.parquet_dir = Path(parquet_dir or MIMIC3_PARQUET_DIR)
        self.split_json = Path(split_json or MIMIC3_SPLIT_JSON)
        self.split = split
        self.materialise_below_bytes = materialise_below_bytes
        if not self.mimic_dir.exists():
            raise FileNotFoundError(
                f"MIMIC-III extract not found at {self.mimic_dir}. "
                "Set MIMIC3_DIR, or download the demo from "
                "https://physionet.org/content/mimiciii-demo/1.4/"
            )
        self.con = duckdb.connect()
        self.con.execute(f"PRAGMA threads={threads}")
        self.available: dict[str, str] = {}
        self.empty_tables: list[str] = []
        self.materialised: list[str] = []
        self._register_views()
        self._register_cohort()
        self.dictionaries = self._load_dictionaries()

    # -- setup -------------------------------------------------------------

    def _source_path(self, stem: str) -> Optional[Path]:
        for base, suffixes in (
            (self.parquet_dir, (".parquet",)),
            (self.mimic_dir, (".csv", ".csv.gz")),
        ):
            if not base.exists():
                continue
            for name in (stem, stem.lower()):
                for suffix in suffixes:
                    candidate = base / f"{name}{suffix}"
                    if candidate.exists():
                        return candidate
        return None

    #: Rows DuckDB samples to infer column types on a large CSV.  Its default of
    #: 20,480 is too small for MIMIC-III - ``CHARTEVENTS.value`` looks numeric
    #: for far longer than that before the first free-text row - and ``-1``
    #: (scan everything) is what made the full release unusable: type inference
    #: alone took 9.45 s on the 103 MB PRESCRIPTIONS and would take minutes on
    #: the 4.3 GB CHARTEVENTS, twice per table.
    BIG_CSV_SAMPLE_ROWS = 1_048_576

    #: Above this, a CSV gets bounded sampling instead of a full scan.
    FULL_SCAN_LIMIT_BYTES = 32 * 1024 * 1024

    def _reader(self, path: Path, for_schema: bool = False) -> str:
        """The DuckDB table function for one file.

        ``for_schema`` is used when only the column *names* are wanted. Names do
        not depend on inferred types, so that probe uses DuckDB's default
        sampling and returns immediately regardless of file size.
        """
        if path.suffix == ".parquet":
            return f"read_parquet('{path}')"
        if for_schema:
            return f"read_csv_auto('{path}', header=true)"
        sample = (
            -1 if path.stat().st_size <= self.FULL_SCAN_LIMIT_BYTES
            else self.BIG_CSV_SAMPLE_ROWS
        )
        return f"read_csv_auto('{path}', header=true, sample_size={sample})"

    def _scan(self, path: Path) -> str:
        """A relation expression for one file, with column names lower-cased.

        The full MIMIC-III release ships upper-case headers and the demo ships
        lower-case ones; everything downstream assumes lower-case.  DuckDB's
        ``normalize_names`` is not used for this, because it renames ``label``
        to ``_label`` - it treats the word as reserved - which silently breaks
        every join against ``D_ITEMS`` and ``D_LABITEMS``.  Aliasing explicitly
        is the only version that means what it says.
        """
        columns = self.con.sql(
            f"SELECT * FROM {self._reader(path, for_schema=True)} LIMIT 0"
        ).columns
        projection = ", ".join(f'"{c}" AS "{c.lower()}"' for c in columns)
        return f"SELECT {projection} FROM {self._reader(path)}"

    def _register_views(self) -> None:
        """Register one relation per table, materialising small CSVs.

        A DuckDB *view* over a CSV re-parses the whole file on every query, so
        a per-stay lookup against the demo's 77 MB ``CHARTEVENTS`` costs a
        second and a 129-stay sweep costs minutes.  Below
        ``materialise_below_bytes`` the file is read into a table once instead,
        which makes a cohort sweep interactive.

        Parquet is always left as a view: it has predicate pushdown and column
        pruning, so a per-stay query touches only the pages it needs, and
        materialising the full release's ``CHARTEVENTS`` (330 M rows) would not
        fit in memory anyway.  That asymmetry is why
        ``tools/convert_mimic_iii_to_parquet.py`` exists.
        """
        registry = {
            **{k: v[0] for k, v in CLINICAL_TABLES.items()},
            **{k: v[0] for k, v in GROUND_TRUTH_TABLES.items()},
            **DICTIONARY_TABLES,
        }
        for view, stem in registry.items():
            path = self._source_path(stem)
            if path is None:
                continue
            scan = self._scan(path)
            # A gzipped CSV expands five- to eightfold, so the on-disk size is a
            # poor proxy for the memory a materialised copy would take. Compressed
            # files get an eighth of the budget.
            size = path.stat().st_size
            budget = (
                self.materialise_below_bytes // 8
                if path.suffixes[-1:] == [".gz"]
                else self.materialise_below_bytes
            )
            if path.suffix != ".parquet" and size <= budget:
                self.con.execute(f"CREATE OR REPLACE TABLE v_{view} AS {scan}")
                self.materialised.append(view)
            else:
                self.con.execute(f"CREATE OR REPLACE VIEW v_{view} AS {scan}")

            # Emptiness, not row count. `count(*)` over a view on the full
            # release's 4.3 GB gzipped CHARTEVENTS decompresses and parses all
            # 330 M rows just to learn a number nothing needs - it turned
            # constructing a MimicSource into a multi-minute operation. LIMIT 1
            # stops at the first row.
            n_rows = len(self.con.sql(f"SELECT 1 FROM v_{view} LIMIT 1").fetchall())
            self.available[view] = stem
            if n_rows == 0:
                # A header-only file is *present but empty*, which is exactly
                # the case for NOTEEVENTS in the demo. Recording it separately
                # is what lets ChartOverview say "this extract has no notes"
                # rather than "this patient has no notes".
                self.empty_tables.append(view)

    def _register_cohort(self) -> None:
        """The set of ICU stays this source will serve.

        With a split file, restricted to that split's ``subject_id`` set, so a
        stay outside it is unreachable rather than merely discouraged. Without one, the cohort is every ICU
        stay in the extract, and :attr:`cohort_warnings` says so.
        """
        subjects: Optional[list] = None
        if self.split and self.split_json.exists():
            splits = json.load(self.split_json.open())
            if self.split not in splits:
                raise ValueError(
                    f"split {self.split!r} not in {self.split_json} (have {sorted(splits)})"
                )
            subjects = list(splits[self.split])

        if subjects is None:
            self.con.execute("CREATE OR REPLACE TABLE cohort AS SELECT * FROM v_icustay")
        else:
            self.con.execute("CREATE OR REPLACE TABLE split_pid(subject_id BIGINT)")
            self.con.executemany(
                "INSERT INTO split_pid VALUES (?)", [(int(s),) for s in subjects]
            )
            self.con.execute(
                """CREATE OR REPLACE TABLE cohort AS
                   SELECT i.* FROM v_icustay i SEMI JOIN split_pid USING(subject_id)"""
            )

    def _load_dictionaries(self) -> dict[str, pd.DataFrame]:
        out: dict[str, pd.DataFrame] = {}
        for view in DICTIONARY_TABLES:
            if view in self.available:
                out[view] = self.con.sql(f"SELECT * FROM v_{view}").df()
            else:
                out[view] = pd.DataFrame()
        return out

    # -- cohort queries ----------------------------------------------------

    @cached_property
    def cohort_warnings(self) -> list[str]:
        """Facts about this extract that would corrupt a result if unnoticed.

        Printed by the run harness rather than buried in a README, because each
        one silently changes what a number means.
        """
        warnings: list[str] = []

        n_stays, n_subjects = self.con.sql(
            "SELECT count(*), count(DISTINCT subject_id) FROM cohort"
        ).fetchone()

        if "patient" in self.available:
            died = self.con.sql(
                """SELECT count(*) FROM v_patient p
                   SEMI JOIN cohort c USING(subject_id) WHERE p.expire_flag = 1"""
            ).fetchone()[0]
            if n_subjects and died == n_subjects:
                warnings.append(
                    f"Every one of the {n_subjects} patients in this cohort has "
                    "expire_flag = 1. This is the MIMIC-III demo, which was drawn "
                    "from patients who died. Mortality labels carry no "
                    "discrimination here and must not be reported as a result."
                )

        if "note" in self.empty_tables:
            warnings.append(
                "NOTEEVENTS is present but empty (0 rows). The MIMIC-III demo "
                "ships no free-text notes; every note-based tool will return an "
                "explicit unavailability statement. Point MIMIC3_DIR at the "
                "credentialed full release to enable them."
            )
        elif "note" not in self.available:
            warnings.append(
                "NOTEEVENTS is absent from this extract; note tools are disabled."
            )

        if n_stays and n_stays < 500:
            warnings.append(
                f"Cohort is {n_stays} ICU stays. Too small for a prevalence, a "
                "calibration curve or a between-arm comparison; use it to "
                "validate the harness, not to produce a result."
            )

        if self.split is None:
            warnings.append(
                "No train/test split is in force. Every stay in the extract is "
                "reachable."
            )
        return warnings

    def cohort_size(self) -> tuple[int, int]:
        return self.con.sql(
            "SELECT count(DISTINCT subject_id), count(*) FROM cohort"
        ).fetchone()

    def stays(
        self,
        admission_locations: Optional[Iterable[str]] = None,
        first_icu_stay_only: bool = True,
        min_pre_icu_minutes: Optional[int] = None,
        require_ed: bool = False,
        limit: Optional[int] = None,
    ) -> pd.DataFrame:
        """Candidate stays for the ED-to-ICU handover scenario."""
        where = ["1=1"]
        if first_icu_stay_only:
            # The first ICU stay of a hospital admission. A readmission to the
            # unit is a different scenario with a different information set.
            where.append(
                "c.icustay_id IN (SELECT min(icustay_id) FROM cohort GROUP BY hadm_id)"
            )
        if admission_locations:
            joined = ", ".join(f"'{loc}'" for loc in admission_locations)
            where.append(f"a.admission_location IN ({joined})")
        if require_ed:
            where.append("a.edregtime IS NOT NULL")
        if min_pre_icu_minutes is not None:
            where.append(
                f"date_diff('minute', a.admittime, c.intime) >= {min_pre_icu_minutes}"
            )
        tail = f"LIMIT {limit}" if limit else ""
        return self.con.sql(
            f"""SELECT c.icustay_id, c.subject_id, c.hadm_id, c.dbsource,
                       c.first_careunit, c.intime,
                       a.admission_type, a.admission_location, a.diagnosis,
                       a.edregtime, a.edouttime,
                       date_diff('minute', a.admittime, c.intime) AS pre_icu_minutes,
                       date_diff('minute', a.edregtime, c.intime) AS ed_to_icu_minutes,
                       p.gender
                FROM cohort c
                JOIN v_admission a USING(hadm_id)
                JOIN v_patient p ON p.subject_id = c.subject_id
                WHERE {' AND '.join(where)}
                ORDER BY c.icustay_id {tail}"""
        ).df()

    def query(self, sql: str) -> pd.DataFrame:
        """Escape hatch for profiling. Views are named ``v_<table>``."""
        return self.con.sql(sql).df()

    # -- stay assembly -----------------------------------------------------

    def load_stay(self, icustay_id: int) -> MimicStay:
        head = self.con.execute(
            "SELECT subject_id, hadm_id FROM cohort WHERE icustay_id = ?", [icustay_id]
        ).df()
        if head.empty:
            raise KeyError(
                f"ICU stay {icustay_id} is not in this cohort"
                + (f" (split {self.split!r})" if self.split else "")
            )
        subject_id = int(head.iloc[0]["subject_id"])
        hadm_id = int(head.iloc[0]["hadm_id"])
        keys = {"subject_id": subject_id, "hadm_id": hadm_id, "icustay_id": icustay_id}

        def fetch(view: str, key: str) -> pd.DataFrame:
            if view not in self.available:
                return pd.DataFrame()
            return self.con.execute(
                f"SELECT * FROM v_{view} WHERE {key} = ?", [keys[key]]
            ).df()

        frames = {
            view: fetch(view, key) for view, (_, key, _, _) in CLINICAL_TABLES.items()
        }

        gt_frames: dict[str, pd.DataFrame] = {
            "icustay_full": frames["icustay"],
            "admission_full": frames["admission"],
            "patient_full": frames["patient"],
        }
        for view, (_, key, _, _) in GROUND_TRUTH_TABLES.items():
            gt_frames[view] = fetch(view, key)

        prior = pd.DataFrame()
        if {"note", "admission"} <= set(self.available) and not frames["icustay"].empty:
            # The Oracle's query (icu_gold.extract.fetch_notes) with its tie at the cut kept whole
            # (PRIOR_DISCHARGE_SUMMARIES), so the agent reads every summary the Oracle reads.
            prior = self.con.execute(
                """WITH cand AS (
                       SELECT n.*, a.admittime AS prior_admittime, a.dischtime AS prior_dischtime,
                              c.admittime AS current_admittime,
                              coalesce(n.charttime, CAST(n.chartdate AS TIMESTAMP)) AS _filed
                       FROM v_note n JOIN v_admission a ON a.hadm_id = n.hadm_id
                            JOIN v_admission c ON c.hadm_id = ?
                       WHERE n.subject_id = ? AND n.hadm_id <> ? AND a.dischtime < ?
                         AND trim(n.category) = 'Discharge summary'
                         AND (n.iserror IS NULL OR n.iserror <> 1))
                   SELECT * EXCLUDE (_filed) FROM cand
                   WHERE _filed >= coalesce((SELECT _filed FROM cand ORDER BY _filed DESC LIMIT 1 OFFSET ?),
                                            TIMESTAMP '1800-01-01')
                   ORDER BY _filed DESC, row_id DESC""",
                [hadm_id, subject_id, hadm_id, pd.Timestamp(frames["icustay"].iloc[0]["intime"]),
                 PRIOR_DISCHARGE_SUMMARIES - 1]).df()

        return MimicStay(
            icustay_id=icustay_id,
            subject_id=subject_id,
            hadm_id=hadm_id,
            frames=frames,
            dictionaries=self.dictionaries,
            _gt_frames=gt_frames,
            empty_tables=tuple(self.empty_tables),
            absent_tables=tuple(v for v in CLINICAL_TABLES if v not in self.available),
            prior_summaries=prior,
        )

    # -- availability profiling -------------------------------------------

    def availability(self, offset_cutoff: int = 0) -> pd.DataFrame:
        """Per-table coverage of the cohort, split at ``offset_cutoff`` minutes.

        The ``pre_cutoff_stays`` column is the one that decides whether the
        ED-to-ICU scenario is viable: a table that only fills up after ICU admission contributes nothing to the
        handover.
        """
        total = self.cohort_size()[1]
        rows = []
        for view, (stem, key, time_col, store_col) in CLINICAL_TABLES.items():
            if view not in self.available or view in {"patient", "admission", "icustay"}:
                continue
            joined = f"""
                FROM v_{view} t
                JOIN cohort c ON t.{key} = c.{key}
            """
            n_rows, n_stays = self.con.sql(
                f"SELECT count(*), count(DISTINCT c.icustay_id) {joined}"
            ).fetchone()
            pre_rows = pre_stays = None
            if time_col:
                pre_rows, pre_stays = self.con.sql(
                    f"""SELECT count(*), count(DISTINCT c.icustay_id) {joined}
                        WHERE date_diff('minute', c.intime,
                              CAST(t.{time_col} AS TIMESTAMP)) <= {offset_cutoff}"""
                ).fetchone()
            rows.append(
                {
                    "table": view,
                    "file": stem,
                    "join_key": key,
                    "time_column": time_col,
                    "store_column": store_col,
                    "rows": n_rows,
                    "stays": n_stays,
                    "stay_coverage": round(n_stays / total, 3) if total else None,
                    "pre_cutoff_rows": pre_rows,
                    "pre_cutoff_stays": pre_stays,
                    "pre_cutoff_coverage": None
                    if pre_stays is None or not total
                    else round(pre_stays / total, 3),
                }
            )
        return pd.DataFrame(rows).sort_values("stay_coverage", ascending=False)
