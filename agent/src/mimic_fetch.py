"""
Retrieval for the MIMIC-III tools.

Each ``fetch_*`` takes the :class:`~mimic_source.MimicStay` and the :class:`~mimic_clock.StayClock` that decides
what may be seen, and returns a plain dict (or ``None``) carrying the true offset of the value it served.
Rendering to clinician-readable text is :mod:`mimic_render`'s job, and the clock's audit log records the access
either way.

Things about MIMIC-III that shape this module:

*   **Laboratory results reach back into the emergency department.** ``LABEVENTS`` is keyed by ``hadm_id``, not by
    the ICU stay, so a chemistry drawn in the ED four hours before the patient reached the unit is in the same
    table and comes back with a negative offset.
*   **The examination is a trajectory.** The nursing flowsheet in ``CHARTEVENTS`` carries the pupils, the breath
    sounds, the skin, the neurological assessment and the lines, each as a dated row with a store stamp.
*   **Two dictionaries.** Every numeric fetch goes through :mod:`mimic_items`, because a heart rate is ``211`` or
    ``220045`` depending on the era and nothing in the row says which.
*   **No structured allergy or past-history table.** The history lives in the discharge summary, which is
    retrospective by construction. :func:`fetch_past_history` therefore reconstructs what can honestly be
    reconstructed - this admission's medication orders, prior hospital admissions and the hospital service - and
    says what it is (MIMIC-III holds no home medication list).
*   **A tool never returns a bare nothing.** Where a source is empty the fetcher returns an explicit record of
    that, so an absence cannot read as a negative finding.
"""

from __future__ import annotations

import re
from typing import Any, Iterable, Optional

import numpy as np
import pandas as pd

import mimic_availability as availability
import mimic_items as items
from mimic_clock import PRE_ICU_LOOKBACK_MINUTES, StayClock, earliest_admissible, format_offset, format_span

#: Rows charted this close to the anchoring entry count as one assessment.
ASSESSMENT_SESSION_WINDOW = 60

#: Free-text chart items that make up the bedside nursing assessment, by label
#: fragment.  Matched on the dictionary label rather than on itemid because the
#: two eras name these differently and there are hundreds of them; the concept
#: map in :mod:`mimic_items` is reserved for things that need a *value*.
NURSING_ASSESSMENT_PATTERNS: dict[str, tuple[str, ...]] = {
    "Neurological": (
        # GCS is charted in the flowsheet like a vital sign and is also the neuro
        # examination, so it belongs in both answers. Leaving it out made the
        # bedside neuro block read as if no coma scale had been done.
        "gcs", "glasgow", "coma scale",
        "level of consciousness", "orientation", "riker", "rass", "sedation",
        "pupil", "speech", "follows commands", "mental status",
    ),
    "Cardiovascular": (
        "heart rhythm", "ectopy", "pulse", "capillary refill", "skin color",
        "edema", "temperature extremities",
    ),
    "Respiratory": (
        "breath sounds", "respiratory pattern", "cough", "secretion", "sputum",
        "chest tube", "o2 delivery device", "airway",
        # the endotracheal tube's type, size, location and mark (2026-12-03, parity check against the Oracle)
        "ett ",
    ),
    "Gastrointestinal": (
        "bowel sounds", "abdominal", "stool", "gi tube", "diet",
    ),
    "Genitourinary": (
        "urine appearance", "urine color", "urine source", "bladder",
    ),
    "Skin and lines": (
        "skin integrity", "impaired skin", "wound", "dressing", "site appear",
        "iv site", "line site",
    ),
    "Pain and safety": (
        "pain level", "pain score", "pain present", "restraint", "safety measures",
        "side rails", "risk for falls",
    ),
}

#: Labels that are set-points, alarm limits or equipment identifiers, never
#: findings.  Excluded everywhere: an alarm limit charted at admission would
#: otherwise be served as if it were a measurement.
NON_FINDING_FRAGMENTS = (
    "alarm", "set)", " set", "tank", "previous weight", "calprevflg",
    "desat limit", "alarm source",
)

#: The D_ITEMS categories whose unmapped chart items the Oracle reads: its chart supplement
#: (oracle/src/icu_gold/extract.py SUPPLEMENT_CATEGORIES, payload icu-gold-v4; tools/test_chart_supplement.py keeps the
#: two equal). Since 2026-12-06 the agent prints every one of these items, the alarm limits and equipment included:
#: the nursing admission form in Background, Respiratory in RespiratorySupport, the rest in NursingAssessment. A mapped
#: item is printed where its concept is (Vitals, RespiratorySupport, ...). Since 2026-12-08 these are parts of the
#: agent's tools Vitals (RespiratorySupport) and NursingAssessmentAndNotes; the names here are the sources'.
SUPPLEMENT_CATEGORIES = (
    "Routine Vital Signs", "Hemodynamics", "Cardiovascular", "Cardiovascular (Pacer Data)",
    "Cardiovascular (Pulses)", "IABP", "Impella", "Neurological",
    "Pain/Sedation", "Pulmonary", "Respiratory", "GI/GU", "General",
    "Adm History/FHPA",
)
ADMISSION_FORM_CATEGORY = "Adm History/FHPA"
RESPIRATORY_CATEGORY = "Respiratory"
#: NursingAssessment's group for a supplement item that no label fragment above places.
CATEGORY_SYSTEM = {
    "Neurological": "Neurological", "Pain/Sedation": "Pain, sedation and delirium",
    "Pulmonary": "Respiratory", "GI/GU": "Gastrointestinal and genitourinary",
    "Cardiovascular": "Cardiovascular", "Cardiovascular (Pulses)": "Cardiovascular",
    "Cardiovascular (Pacer Data)": "Cardiovascular", "Hemodynamics": "Cardiovascular",
    "IABP": "Cardiovascular", "Impella": "Cardiovascular",
    "Routine Vital Signs": "Vital-sign details", "General": "General",
}
assert set(CATEGORY_SYSTEM) | {ADMISSION_FORM_CATEGORY, RESPIRATORY_CATEGORY} == set(SUPPLEMENT_CATEGORIES)
#: Mapped concepts that no other tool prints: NursingAssessment lists them under General.
GENERAL_CONCEPTS = ("Weight", "Height")
#: Mapped respiratory settings with a text value: the ventilator table holds numbers only and the settings block the
#: latest value, so RespiratorySupport lists their changes with its other entries (since 2026-12-06).
RESPIRATORY_TEXT_CONCEPTS = ("Ventilator mode",)
#: The group of set-points, alarm limits and equipment among the supplement items.
SETTINGS_GROUP = "Settings, alarm limits and equipment"
SETTING_FRAGMENTS = NON_FINDING_FRAGMENTS + (
    "apnea interval", "ventilator type", "humidification", "inspired gas temp",
)


def _num(value: Any) -> Optional[float]:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return None if pd.isna(out) else out


def _clean(value: Any) -> Optional[str]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value).strip()
    return text or None


def _store(row) -> Optional[float]:
    """The row's store offset, or ``None`` where the table carries no stamp.

    Every ``clock.record`` on a store-stamped table must pass this. Omitting it
    does not fail: it silently removes those accesses from the late-entry
    audit. Two tools were missing it and reported zero late entries while their
    output visibly changed between the two boundary settings.
    """
    value = row.get("_store_offset") if hasattr(row, "get") else None
    return None if value is None or pd.isna(value) else float(value)


def _is_finding(label: str) -> bool:
    low = label.casefold()
    return not any(fragment in low for fragment in NON_FINDING_FRAGMENTS)


def _is_setting(label: str) -> bool:
    """A set-point, alarm limit or piece of equipment ("Paw High", "Apnea Interval", "Ventilator Tank #1")."""
    low = label.casefold().strip()
    return any(fragment in low for fragment in SETTING_FRAGMENTS) or bool(re.search(r"\b(high|low)$", low))


def _nursing_system(label: str) -> Optional[str]:
    """NursingAssessment's group for a finding its label fragments place, else None."""
    if not _is_finding(label):
        return None
    low = label.casefold()
    return next((system for system, fragments in NURSING_ASSESSMENT_PATTERNS.items()
                 if any(f in low for f in fragments)), None)


def _supplement_rows(stay, labelled: pd.DataFrame, categories) -> pd.Series:
    """Which rows of a labelled chart slice are unmapped items of ``categories`` that no label fragment gives to
    NursingAssessment (those it prints already)."""
    if labelled.empty:
        return pd.Series(False, index=labelled.index)
    category = labelled["category"].map(_clean)
    unmapped = labelled["itemid"].map(lambda i: items.concept_for(int(i)) is None)
    fragment = labelled["label"].astype(str).map(_nursing_system).notna()
    return category.isin(set(categories)) & unmapped & ~fragment


#: MetaVision's build markers on some D_ITEMS labels ("Safety Measures_U_1", "Side Rails_V2"): printed without them
#: (2026-12-06); the item, and what the Oracle reads of it, stay the same.
LABEL_BUILD_SUFFIX = re.compile(r"_(?:V\d+|U_\d+|New|OLD_\d+)$")
#: A MetaVision checkbox (D_ITEMS param_type "Checkbox") is charted 1 or 0: printed as yes or no (2026-12-06).
CHECKBOX_TEXT = {"1": "yes", "0": "no"}


def display_label(label) -> str:
    """A chart item's label as the tools print it: without MetaVision's build marker."""
    return LABEL_BUILD_SUFFIX.sub("", str(label)).strip()


def display_value(value, param_type=None) -> Optional[str]:
    """A chart value as the tools print it: a checkbox as yes or no, anything else as charted."""
    text = _clean(value)
    if text is not None and _clean(param_type) == "Checkbox":
        return CHECKBOX_TEXT.get(text, text)
    return text


def _change_log(rows: pd.DataFrame, skip=()) -> tuple[list[dict], list]:
    """Each item when first charted and whenever its value changed, oldest first, grouped by minute.

    An unchanged repeat adds nothing but a time, so it is left out; rows in ``skip`` (already printed) set the
    previous value without being listed. An item charted with several values in one minute (a multi-select such as
    'Safety Measures', 'CV - past medical history' or 'Use of assistive devices') is compared as the set of those
    values, and printed whole when that set changes. Until 2026-12-07 each value was compared with the item's last
    single value, so such an item was printed again at every re-charting although nothing had changed (seen in the
    action space UI); on 11 windows the distinct findings printed stayed identical.
    Returns the entries and the index of the rows listed.
    """
    groups: dict[tuple[int, str], list[tuple[Any, str]]] = {}
    for idx, row in rows.sort_values("_offset", kind="stable").iterrows():
        value = display_value(row.get("value"), row.get("param_type"))
        if value is None:
            continue
        unit = _clean(row.get("valueuom")) or ""
        groups.setdefault((int(row["_offset"]), str(row["label"])), []).append(
            (idx, f"{value}{(' ' + unit) if unit else ''}"))
    previous: dict[str, frozenset] = {}
    history: dict[int, list[str]] = {}
    used = []
    for (minute, label), members in groups.items():       # in time order: the rows were sorted before grouping
        values = frozenset(text for _, text in members)
        if previous.get(label) == values:
            continue
        previous[label] = values
        shown = set()
        for idx, text in members:
            if idx in skip or text in shown:
                continue
            shown.add(text)
            history.setdefault(minute, []).append(f"{display_label(label)}: {text}")
            used.append(idx)
    return [{"offset": o, "when": format_offset(o), "findings": f} for o, f in sorted(history.items())], used


def _labelled_chart(stay, frame: pd.DataFrame) -> pd.DataFrame:
    """Attach the dictionary label to a slice of ``CHARTEVENTS``."""
    if frame is None or frame.empty:
        return pd.DataFrame()
    d_items = stay.dictionaries.get("d_items", pd.DataFrame())
    if d_items.empty:
        out = frame.copy()
        out["label"] = None
        return out
    # param_type since 2026-12-06: a checkbox is printed as yes / no (display_value)
    columns = [c for c in ("itemid", "label", "dbsource", "unitname", "category", "param_type") if c in d_items.columns]
    return frame.merge(d_items[columns], on="itemid", how="left")


def _drop_errors(frame: pd.DataFrame) -> pd.DataFrame:
    """MIMIC-III flags retracted chart rows; a retracted value is not a value."""
    if frame is None or frame.empty or "error" not in frame.columns:
        return frame
    flag = pd.to_numeric(frame["error"], errors="coerce").fillna(0)
    return frame[flag == 0]


def _drop_rewritten(frame: pd.DataFrame) -> pd.DataFrame:
    """MetaVision rows that were cancelled, or rewritten and replaced by a corrected row.

    The corrected row is kept, as the physician console keeps it. Strictly the bedside
    saw the original until the rewrite was saved; the correction is a small piece of
    hindsight, stated in the planning note ``PLAN_AVAILABILITY.md``.
    """
    if frame is None or frame.empty:
        return frame
    keep = pd.Series(True, index=frame.index)
    if "statusdescription" in frame.columns:
        keep &= frame["statusdescription"].astype(str).str.strip() != "Rewritten"
    if "cancelreason" in frame.columns:
        keep &= pd.to_numeric(frame["cancelreason"], errors="coerce").fillna(0) == 0
    return frame[keep]


def _lab_delays(frame: pd.DataFrame) -> pd.Series:
    """Minutes from draw to result for each LABEVENTS row (``mimic_availability``).

    Looked up by the name the physician console shows ("Glucose (Blood)"), not by
    itemid, so both readers hold a result back equally long. The two differ only where
    a blood-gas analyser and the main laboratory share a name - glucose and haemoglobin -
    and there the slower turnaround is taken.
    """
    cache: dict = {}
    names = [f"{_clean(label)} ({_clean(fluid)})" for label, fluid in zip(frame["label"], frame["fluid"])]
    return pd.Series([cache.setdefault(n, availability.lab_delay_by_name(n)) for n in names],
                     index=frame.index, dtype=float)


def _lab_rows(stay, clock: StayClock, fluid: Optional[str] = None,
              exclude_fluid: Optional[str] = None) -> pd.DataFrame:
    """LABEVENTS rows whose result had come back by the cutoff, with label and fluid.

    ``charttime`` is the draw. Until 2026-10-14 a result was served from that moment;
    now from the draw plus the laboratory's MIMIC-IV turnaround for the analyte - a
    blood gas after ~3 min, a potassium after ~65 min. Since 2026-10-15 the draw is
    first moved onto the record's clock: in summer LABEVENTS reads an hour early. Since
    2026-10-16 a result MetaVision copied into the ICU chart (64 % of rows) is admitted at
    its real result time, the copy's storetime; only the rest use the median.
    """
    lab = stay.lab
    d_lab = stay.dictionaries.get("d_labitems", pd.DataFrame())
    if lab is None or lab.empty or d_lab.empty:
        return pd.DataFrame()
    # LABEVENTS runs an hour behind the rest of the record for most of the year; put it on
    # the record's clock first. A result MetaVision copied into the ICU chart carries its
    # own offset and its real result time; the rest take the admission's offset and the
    # median turnaround (mimic_availability).
    real = availability.lab_result_times(stay.icustay_id)
    row_ids = lab["row_id"].astype("Int64") if "row_id" in lab.columns else pd.Series(pd.NA, index=lab.index)
    own = row_ids.map(lambda r: real.get(int(r)) if pd.notna(r) else None)
    shift = pd.Series(availability.lab_clock_shift(stay.icustay_id, clock.offsets(lab["charttime"])),
                      index=lab.index, dtype=float)
    shift = own.map(lambda v: v[0] if v else None).astype(float).fillna(shift)
    lab = lab.assign(charttime=pd.to_datetime(lab["charttime"], errors="coerce")
                     + pd.to_timedelta(shift, unit="min"),
                     _result_delay=own.map(lambda v: v[1] if v else None).astype(float))
    merged = lab.merge(d_lab[["itemid", "label", "fluid", "category"]], on="itemid", how="inner")
    if fluid is not None:
        merged = merged[merged["fluid"].astype(str).str.casefold() == fluid.casefold()]
    if exclude_fluid is not None:
        merged = merged[merged["fluid"].astype(str).str.casefold() != exclude_fluid.casefold()]
    if merged.empty:
        return merged
    real = merged["_result_delay"].notna()
    merged["_result_basis"] = np.where(real, "result time", "turnaround")
    out = clock.clip_delayed(merged, "charttime", merged["_result_delay"].fillna(_lab_delays(merged)))
    # From 48 h before the unit door, as the Oracle's labs (icu_gold.extract LAB_LOOKBACK_MIN); since 2026-12-07 the
    # clock itself reaches back over the whole admission for every other source (mimic_clock.WHOLE_ADMISSION_MINUTES).
    return out[out["_offset"] >= -PRE_ICU_LOOKBACK_MINUTES] if not out.empty else out


def _specimen_rows(stay, clock: StayClock) -> pd.DataFrame:
    """MICROBIOLOGYEVENTS rows of specimens taken inside the window, with ``_taken``.

    A row with only a date is placed at the end of that day, as a note with only a date
    is - it could have been taken at any hour of it. Until 2026-10-14 such rows were
    dropped here and shown from midnight in the physician console.
    """
    micro = stay.micro
    if micro is None or micro.empty:
        return pd.DataFrame()
    micro = micro.copy()
    taken = pd.to_datetime(micro["charttime"], errors="coerce")
    if "chartdate" in micro.columns:
        taken = taken.fillna(pd.to_datetime(micro["chartdate"], errors="coerce")
                             + pd.Timedelta(hours=23, minutes=59))
    micro["_taken"] = taken
    return clock.clip(micro, "_taken", scope="result")


# --------------------------------------------------------------------------
# Laboratory
# --------------------------------------------------------------------------


# --------------------------------------------------------------------------
# Vital signs
# --------------------------------------------------------------------------


def _vital_frame(stay, clock: StayClock, scope: str = "result",
                 provenance: Optional[Iterable[str]] = None) -> pd.DataFrame:
    """Admissible chart rows for every mapped vital-sign concept, normalised.

    ``provenance`` restricts to concepts produced a given way - see
    :data:`mimic_items.Provenance`. ``("device",)`` gives the signals a monitor
    produced without a human choosing the value or the moment, which is the
    feature set for a model meant to predict the patient rather than the
    clinician. ``None`` keeps everything, which is what the agent's tools want:
    a GCS is poor training data and excellent context.
    """
    chart = _drop_errors(stay.chart)
    if chart is None or chart.empty:
        return pd.DataFrame()
    if provenance is not None:
        wanted = set(items.itemids_by_provenance(*provenance))
    else:
        wanted = set()
        for concept in items.VITAL_CONCEPTS + items.GCS_CONCEPTS:
            wanted.update(concept.itemids)
    slice_ = chart[chart["itemid"].astype("Int64").isin(wanted)]
    if slice_.empty:
        return pd.DataFrame()
    admissible = clock.clip(slice_, "charttime", scope=scope, store_col="storetime")
    if admissible.empty:
        return pd.DataFrame()
    return items.normalise(admissible)


def fetch_vital_sign_results(stay, clock: StayClock) -> dict:
    """Summary of every vital-sign concept on record inside the window.

    Latest value plus median, range, count and span, so that a handover line reads the way a handover line
    reads.  Textual
    concepts (rhythm) carry their most recent value instead of a median.
    """
    frame = _vital_frame(stay, clock)
    if frame.empty:
        clock.record("VitalSigns", "vital signs", None, "denied")
        return {}

    out: dict[str, dict] = {}
    for concept_name, block in frame.groupby("concept"):
        block = block.sort_values("_offset")
        latest = block.iloc[-1]
        offset = int(latest["_offset"])
        store = latest.get("_store_offset")
        clock.record(
            "VitalSigns", str(concept_name), offset,
            "context" if offset <= clock.context_cutoff else "result",
            store_offset=None if pd.isna(store) else store,
        )
        concept = items.concept_for(int(latest["itemid"]))
        if concept is not None and concept.textual:
            out[str(concept_name)] = {
                "latest_text": _clean(latest.get("value")),
                "unit": "",
                "n": int(len(block)),
                "latest_offset": offset,
                "latest_when": format_offset(offset),
                "textual": True,
            }
            continue
        values = pd.to_numeric(block["value_canonical"], errors="coerce").dropna()
        if values.empty:
            continue
        out[str(concept_name)] = {
            "latest": float(values.iloc[-1]),
            "median": float(values.median()),
            "minimum": float(values.min()),
            "maximum": float(values.max()),
            "n": int(len(values)),
            "unit": str(latest.get("concept_unit") or ""),
            "latest_offset": offset,
            "latest_when": format_offset(offset),
            "span_minutes": int(block["_offset"].max() - block["_offset"].min()),
            "textual": False,
        }
        if str(concept_name).startswith("GCS "):
            # the component as charted ("No Response-ETT"), so the summary can say intubated (2026-12-07)
            out[str(concept_name)]["latest_raw"] = _clean(block.loc[values.index[-1]].get("value"))

    gcs = _gcs_total(frame)
    if gcs is not None:
        out["Glasgow Coma Scale"] = gcs
    # A coma scale is read as one thing: the total and the three components that
    # make it (2026-09-16). Four separate rows made the reader add up.
    components = {}
    for name, short in (("GCS eye opening", "E"), ("GCS verbal response", "V"),
                        ("GCS motor response", "M")):
        reading = out.pop(name, None)
        if reading is None:
            continue
        score = reading.get("latest")
        if score is None and reading.get("latest_text"):
            token = str(reading["latest_text"]).strip().split()[0]
            score = float(token) if token.replace(".", "", 1).isdigit() else None
        text = reading.get("latest_text") or reading.get("latest_raw")
        components[short] = {
            "score": score,
            "text": text,
            "when": reading.get("latest_when"),
            "intubated": short == "V" and bool(re.search(items.INTUBATED_VERBAL, str(text or ""))),
        }
    if components:
        entry = out.get("Glasgow Coma Scale") or {
            "latest": None, "unit": "", "n": 1, "textual": False,
            "latest_when": next(iter(components.values()))["when"],
        }
        entry["components"] = components
        out["Glasgow Coma Scale"] = entry
    return out


def _gcs_total(frame: pd.DataFrame) -> Optional[dict]:
    """The GCS total, read where charted and reconstructed where not.

    CareVue charts ``198`` (a precomputed total) alongside the three
    components; MetaVision charts only the components, as free text prefixed by
    the score ("5 Oriented", "1.0 ET/Trach").  Reconstructing from components is
    therefore the only route that covers both eras, and the components are also
    what a clinician actually reports.
    """
    if frame.empty:
        return None

    def _score(series: pd.Series) -> Optional[float]:
        numeric = pd.to_numeric(series, errors="coerce").dropna()
        if not numeric.empty:
            return float(numeric.iloc[-1])
        # MetaVision stores the score as the leading token of a text value.
        for value in reversed(series.dropna().astype(str).tolist()):
            token = value.strip().split()[0] if value.strip() else ""
            try:
                return float(token)
            except ValueError:
                continue
        return None

    charted = frame[frame["concept"] == "GCS total"].sort_values("_offset")
    if not charted.empty:
        total = _score(charted["value_canonical"])
        if total is not None:
            return {
                "latest": total,
                "unit": "",
                "n": int(len(charted)),
                "latest_offset": int(charted.iloc[-1]["_offset"]),
                "latest_when": format_offset(int(charted.iloc[-1]["_offset"])),
                "basis": "charted total (CareVue itemid 198)",
                "textual": False,
            }

    parts: dict[str, float] = {}
    offsets: list[int] = []
    for name in ("GCS eye opening", "GCS verbal response", "GCS motor response"):
        block = frame[frame["concept"] == name].sort_values("_offset")
        if block.empty:
            continue
        candidate = _score(block["value_canonical"])
        if candidate is None:
            candidate = _score(block["value"])
        if candidate is None:
            continue
        parts[name] = candidate
        offsets.append(int(block.iloc[-1]["_offset"]))
    if len(parts) < 3:
        return None
    return {
        "latest": float(sum(parts.values())),
        "unit": "",
        "n": 1,
        "latest_offset": max(offsets),
        "latest_when": format_offset(max(offsets)),
        "basis": "reconstructed from eye + verbal + motor components",
        "components": {k.replace("GCS ", ""): v for k, v in parts.items()},
        "textual": False,
    }


def fetch_vital_series(stay, clock: StayClock, every: int = 5,
                       provenance: Optional[Iterable[str]] = None) -> dict:
    """The vital-sign trajectory as an aligned table, thinned to one point per
    ``every`` minutes.

    The raw sequence rather than a summary. The nursing flowsheet is roughly hourly but *starts before the unit
    door* for most stays. For monitor-resolution data see :mod:`mimic_waveforms`.
    """
    frame = _vital_frame(stay, clock, provenance=provenance)
    if frame.empty:
        clock.record("VitalSeries", "vital series", None, "denied")
        return {"series": {}, "grid": [], "every_minutes": every,
                "provenance": list(provenance) if provenance else "all"}

    numeric = frame[frame["concept"].notna()].copy()
    numeric = numeric[pd.to_numeric(numeric["value_canonical"], errors="coerce").notna()]
    if numeric.empty:
        return {"series": {}, "grid": [], "every_minutes": every}

    every = max(int(every), 1)
    numeric["bucket"] = (numeric["_offset"] // every).astype(int) * every
    grid = sorted(numeric["bucket"].unique().tolist())

    series: dict[str, dict] = {}
    for concept_name, block in numeric.groupby("concept"):
        # Every distinct reading of the point, in charting order: one number, or a list when a second reading falls
        # into the same point (2026-12-03, information parity: the LightGBM model reads each charted value, and a
        # median hid a temperature pair charted two minutes apart).
        block = block.assign(_cell=pd.to_numeric(block["value_canonical"], errors="coerce").round(2).astype(object))
        if concept_name == "GCS verbal response":
            # MIMIC scores "No Response-ETT" (CareVue "1.0 ET/Trach") as 1; the bedside adds T, verbal not testable
            # with an artificial airway, so intubation does not read as a fall of four points (2026-12-07)
            tube = block["value"].astype(str).str.contains(items.INTUBATED_VERBAL, regex=True)
            block.loc[tube, "_cell"] = [f"{float(v):g}T" for v in block.loc[tube, "value_canonical"]]
        by_bucket = (
            block.sort_values("_offset").groupby("bucket")["_cell"]
            .agg(lambda col: list(dict.fromkeys(v if isinstance(v, str) else float(v) for v in col)))
            .reindex(grid)
        )
        values = [None if not isinstance(v, list) or not v else (v[0] if len(v) == 1 else v)
                  for v in by_bucket.tolist()]
        if all(v is None for v in values):
            continue
        unit = str(block.iloc[0].get("concept_unit") or "")
        series[str(concept_name)] = {"unit": unit, "values": values}
        last = int(block["_offset"].max())
        store = block["_store_offset"].dropna()
        clock.record(
            "VitalSeries", str(concept_name), last,
            "context" if last <= clock.context_cutoff else "result",
            store_offset=None if store.empty else store.max(),
        )

    return {
        "series": series,
        "grid": [int(g) for g in grid],
        "every_minutes": every,
        "source": "nursing flowsheet",
        "provenance": list(provenance) if provenance else "all",
    }


# --------------------------------------------------------------------------
# Assessment: examination, nursing, history
# --------------------------------------------------------------------------


def fetch_nursing_assessment(stay, clock: StayClock) -> Optional[dict]:
    """The bedside assessment nearest the cutoff, grouped by organ system.

    The clock restricts the rows to the assessment window, so the latest admissible session is by construction
    one the physician could have read. Anchoring is on the latest admissible finding rather than the earliest:
    the flowsheet is charted continuously rather than as a single admission document, so "the earliest row in the
    window" is an arbitrary point in a stream, while "the most recent set of findings before the cutoff" is what a
    physician walking in would read.
    """
    chart = _drop_errors(stay.chart)
    if chart is None or chart.empty:
        clock.record("NursingAssessment", "nursing assessment", None, "denied")
        return None

    admissible = clock.clip(chart, "charttime", scope="assessment", store_col="storetime")
    if admissible.empty:
        # Until 2026-12-07 this said that an assessment existed but was written after this moment: a fact about the
        # future (fresh review). Now the same as an empty chart.
        clock.record("NursingAssessment", "withheld by boundary", None, "denied")
        return None

    labelled = _labelled_chart(stay, admissible)
    labelled = labelled[labelled["label"].notna()]
    if labelled.empty:
        return None

    # The findings its label fragments place, then (since 2026-12-06) every other unmapped chart item of the
    # Oracle's supplement categories that neither RespiratorySupport nor Background prints, by its D_ITEMS category,
    # and weight and height; set-points, alarm limits and equipment as a group of their own.
    system_of: dict[int, str] = {}
    for idx, label in labelled["label"].astype(str).items():
        system = _nursing_system(label)
        if system is not None:
            system_of[idx] = system
    supplement = _supplement_rows(stay, labelled, CATEGORY_SYSTEM)
    general_ids = {i for c in items.ANTHROPOMETRIC_CONCEPTS if c.name in GENERAL_CONCEPTS for i in c.itemids}
    general = labelled["itemid"].astype("Int64").isin(general_ids)
    for idx in labelled.index[supplement | general]:
        if idx in system_of:
            continue
        label = str(labelled.at[idx, "label"])
        system_of[idx] = (SETTINGS_GROUP if _is_setting(label) else "General" if general[idx]
                          else CATEGORY_SYSTEM[_clean(labelled.at[idx, "category"])])
    if not system_of:
        return None

    selected = labelled.loc[sorted(system_of)]
    # The session is filtered on the fractional offset and only *displayed* as
    # whole minutes. Filtering on int(max) - as this did until 2026-09-22 - put
    # the newest rows (230.35) just outside between(170, 230) while the
    # previous hour's (170.35) stayed in, so the block showed the previous
    # assessment under the latest timestamp: an SpO2 of 97 from 2 h 50 min
    # printed as the 3 h 50 min finding while the chart said 92.
    latest = float(selected["_offset"].max())
    anchor = int(latest)
    session = selected[
        selected["_offset"].between(latest - ASSESSMENT_SESSION_WINDOW, latest)
    ]
    if session.empty:
        session = selected
    # One value per finding, the most recent. An item charted twice inside the
    # hour would otherwise print twice under one timestamp with no times.
    session = (session.sort_values("_offset")
                      .drop_duplicates(subset=["label"], keep="last")
                      .sort_index())

    findings: dict[str, list[str]] = {}
    coma_scale: dict[str, str] = {}
    for idx, row in session.iterrows():
        system = system_of[idx]
        label = str(row["label"])
        value = display_value(row.get("value"), row.get("param_type"))
        if value is None:
            continue
        # The three coma-scale rows are one finding, written as one.
        low_label = label.casefold()
        if "gcs" in low_label or "glasgow" in low_label:
            for part in ("eye", "verbal", "motor"):
                if part in low_label:
                    coma_scale[part] = value
                    break
            continue
        unit = _clean(row.get("valueuom")) or ""
        text = f"{display_label(label)}: {value}{(' ' + unit) if unit else ''}".strip()
        # A finding from earlier in the session says when, so the block's
        # timestamp is never read as the time of every line in it.
        if latest - float(row["_offset"]) > 10:
            text += f" (charted {format_offset(int(row['_offset']))})"
        findings.setdefault(system, [])
        if text not in findings[system]:
            findings[system].append(text)
    if coma_scale:
        ordered = [f"{part} {coma_scale[part]}" for part in ("eye", "verbal", "motor")
                   if part in coma_scale]
        findings.setdefault("Neurological", []).insert(
            0, "Glasgow Coma Scale: " + ", ".join(ordered)
        )

    if not findings:
        return None

    store = session["_store_offset"].dropna()
    clock.record(
        "NursingAssessment", "nursing assessment", anchor, "assessment",
        store_offset=None if store.empty else store.max(),
    )

    # Since 2026-12-03 (information parity with the Oracle, which reads every assessment of the stay): the earlier
    # findings too, each when first charted and whenever its value changed. A repeat of the same value adds nothing
    # but a time, so it is left out; what the latest assessment shows is not repeated.
    history, used = _change_log(selected, skip=set(session.index))
    if used:
        rows = selected.loc[used]
        hstore = rows["_store_offset"].dropna()
        clock.record("NursingAssessment", "earlier findings", int(rows["_offset"].max()), "assessment",
                     store_offset=None if hstore.empty else hstore.max())
    return {
        "offset": anchor,
        "when": format_offset(anchor),
        "findings": findings,
        "n_rows": int(len(session)),
        "history": history,
    }


#: Prescription entries that are fluids, flushes or diluents rather than drugs
#: a patient would name.  Filtered out of the *patient's* brief only - the
#: physician-facing therapy list keeps them, because a running crystalloid is
#: clinically relevant and a patient saying "I'm on sodium chloride flush" is
#: not a patient.
FLUID_FRAGMENTS = (
    "sodium chloride 0.9%  flush", "flush", "ns ", "1/2 ns", "d5w", "d5 ",
    "iso-osmotic", "dextrose", "sterile water", "0.9% sodium chloride",
    "lactated ringers", "free water", "heparin flush",
)


def _prescription_window(frame: pd.DataFrame, clock: StayClock) -> pd.DataFrame:
    """Prescriptions whose dated day had ended by the cutoff.

    ``PRESCRIPTIONS.startdate`` is a **date**: an order entered at 22:00 is stamped
    00:00 that morning. Until 2026-10-14 such an order was admitted from midnight and
    flagged "prescribed today" - and the flag did not stop the leak: in 29 % of the
    708 test windows a drug on that list (norepinephrine, cisatracurium,
    piperacillin/tazobactam) was first given more than two hours *after* the window.
    Telling a reader a time is uncertain does not make it use the uncertainty
    (``llm-ignores-stated-availability-boundary``). So an order is admitted once its
    whole day lies before the cutoff, the rule date-only notes follow.

    ``_offset`` is the start of the dated day, ``_offset_latest`` its end - the moment
    the order is admitted, and the time the audit records.
    """
    if frame is None or frame.empty:
        return pd.DataFrame()
    out = frame.copy()
    start = pd.to_datetime(out["startdate"], errors="coerce")
    out["_offset"] = clock.offsets(start)
    out["_offset_latest"] = clock.offsets(start + pd.Timedelta(hours=23, minutes=59))
    lo = clock.context_cutoff - clock.lookback
    return out[(out["_offset"] >= lo) & (out["_offset_latest"] <= clock.context_cutoff)]


def _dated(row) -> str:
    """A date-only order, said as the day it falls in rather than a false minute."""
    return (f"dated the day from {format_span(row['_offset'])} to "
            f"{format_span(row['_offset_latest'])} after ICU admission")


def fetch_home_medication(stay, clock: StayClock, patient_facing: bool = False) -> list[dict]:
    """Medication on record at or before the cutoff.

    ``patient_facing`` drops fluids, flushes and diluents: they belong in the
    physician's therapy review and not in a patient's account of what they take.
    """
    admissible = _prescription_window(stay.prescription, clock)
    if admissible.empty:
        return []
    out: list[dict] = []
    for _, row in admissible.sort_values("_offset").iterrows():
        name = _clean(row.get("drug")) or _clean(row.get("drug_name_generic"))
        if name is None:
            continue
        if patient_facing and any(f in name.casefold() for f in FLUID_FRAGMENTS):
            continue
        dose = " ".join(
            str(p) for p in (row.get("dose_val_rx"), row.get("dose_unit_rx")) if _clean(p)
        )
        entry = {
            "drug": name,
            "dose": dose or None,
            "route": _clean(row.get("route")),
            "offset": int(row["_offset_latest"]),
            "when": _dated(row),
        }
        if entry not in out:
            out.append(entry)
    return out


def fetch_past_history(stay, clock: StayClock, tool: str = "Background") -> dict:
    """What can honestly be reconstructed of the past medical history.

    MIMIC-III has no structured history table, and MIRA's route - a history extracted from the discharge summary,
    a document written after the outcome was known - would leak the future. So this returns three things that
    *are* admissible and says what it is:

    * this admission's medication orders, from ``PRESCRIPTIONS`` rows dated before
      the cutoff's day (orders, not a home medication list: MIMIC-III holds none);
    * prior hospital admissions for the same patient, by count and recency,
      from ``ADMISSIONS`` - a readmission within a month is history;
    * the hospital service, the latest by the cutoff.

    The narrative history, when it exists, comes from the patient or from
    ``NoteSearch`` against a full-release ``NOTEEVENTS``.
    """
    out: dict[str, Any] = {
        "reconstructed": True,
        "medications": [],
        "prior_admissions": None,
        "service": None,
    }

    medications = fetch_home_medication(stay, clock)
    out["medications"] = medications
    if medications:
        # Recorded against the end of the dated day - see _prescription_window.
        latest = max(m["offset"] for m in medications)
        clock.record(tool, "pre-admission medication", latest, "assessment")
    else:
        clock.record(tool, "pre-admission medication", None, "denied")

    service = stay.service
    if service is not None and not service.empty:
        admissible = clock.clip(service, "transfertime", scope="assessment")
        if not admissible.empty:
            row = admissible.sort_values("_offset").iloc[-1]
            out["service"] = _clean(row.get("curr_service"))
            clock.record(tool, "admitting service", int(row["_offset"]), "assessment")

    return out


def fetch_prior_admissions(stay, clock: StayClock) -> dict:
    """Earlier hospital admissions for this patient, from before the cutoff.

    Deliberately narrow: the count, the most recent admission date and its
    reason.  Anything more would be reading the record of a previous stay,
    which a physician taking a handover would not have open.
    """
    return {
        "available": False,
        "note": (
            "Prior-admission history requires the whole ADMISSIONS table for "
            "this patient; the source restricts to the admission under "
            "assessment. Ask the patient, or enable a full-release extract."
        ),
    }


# --------------------------------------------------------------------------
# Therapy
# --------------------------------------------------------------------------


#: ``CurrentTherapy`` lists every administration of the stay up to the cutoff since 2026-12-03 (information parity
#: with the Oracle, which reads the whole stay; before: running + stopped in the last 6 h, vasopressors 8 h).
_VASOPRESSOR_IDS = {i for name in items.PRESSOR_ONLY for i in items.VASOPRESSOR_ITEMIDS[name]}


def _given_rows(stay, clock: StayClock, scope: str = "result") -> pd.DataFrame:
    """Administrations readable at the cutoff, from the stay's era's infusion table.

    MetaVision rows are spans (``StayClock.clip_spans``): admitted from their start,
    ``_running`` while they last past the cutoff. A CareVue row is a single charted
    entry and keeps the storetime rule. Adds ``_end`` - the end where it is known by
    the cutoff, else the start.
    """
    parts = []
    mv = _drop_rewritten(getattr(stay, "input_mv", None))
    if mv is not None and not mv.empty:
        parts.append(clock.clip_spans(mv, "starttime", "endtime", store_col="storetime",
                                      scope=scope))
    cv = getattr(stay, "input_cv", None)
    if cv is not None and not cv.empty:
        rows = clock.clip(cv, "charttime", scope=scope, store_col="storetime")
        parts.append(rows.assign(_end_offset=rows["_offset"], _span=False, _running=False))
    parts = [p for p in parts if not p.empty]
    if not parts:
        return pd.DataFrame()
    rows = pd.concat(parts, ignore_index=True)
    rows["_end"] = rows["_end_offset"].where(~rows["_running"] & rows["_end_offset"].notna(),
                                             rows["_offset"])
    return rows


def fetch_current_therapy(stay, clock: StayClock) -> dict:
    """What is running at the cutoff, everything given before in this stay, and every medication order so far.

    * ``INPUTEVENTS_MV`` / ``INPUTEVENTS_CV`` are actual administrations, with a rate
      where one applies. A running infusion shows
      its start and rate, never its end or total: both lie in the future
      (``StayClock.clip_spans``). One that stopped shows what was given.
    * ``PRESCRIPTIONS`` are orders, dated without a time, admitted once their day has
      ended (``_prescription_window``); one counts as current if its stop date is not
      already past.

    Until 2026-10-14 every infusion row since the day before admission was listed as
    "running", oldest first, and the renderer kept forty: at 54 h a norepinephrine
    stopped two days earlier led the list, in 95 % of the test windows something stopped
    was called running, and the storetime rule hid most of what actually ran.
    """
    out: dict[str, Any] = {"medications": [], "infusions": []}

    admissible = _prescription_window(stay.prescription, clock)
    if not admissible.empty:
        end = clock.offsets(admissible["enddate"])
        current = end.isna() | (end >= clock.context_cutoff)
        # every order so far, current first, then the stopped ones newest first (2026-12-03, parity with the Oracle)
        ordered = admissible.assign(_current=current, _end_order=end.fillna(float("inf")))
        ordered = ordered.sort_values(["_current", "_end_order", "_offset_latest"], ascending=[False, False, False])
        for _, row in ordered.iterrows():
            name = _clean(row.get("drug"))
            if name is None:
                continue
            dose = " ".join(
                str(p) for p in (row.get("dose_val_rx"), row.get("dose_unit_rx"))
                if _clean(p)
            )
            clock.record("CurrentTherapy", name, int(row["_offset_latest"]), "assessment")
            out["medications"].append(
                {
                    "drug": name,
                    "dosage": dose or None,
                    "route": _clean(row.get("route")),
                    "offset": int(row["_offset_latest"]),
                    "when": _dated(row),
                    "current": bool(row["_current"]),
                }
            )

    rows = _given_rows(stay, clock, scope="context")
    if not rows.empty:
        labelled = _labelled_chart(stay, rows)
        if not labelled.empty:
            labelled = labelled.sort_values(["_running", "_end", "_offset"],
                                            ascending=[False, False, False])
        # a rate's history: the spans that ended (a one-minute row is a single entry, as in
        # StayClock.clip_spans and the console)
        ended = rows[~rows["_running"] & rows["_span"].astype(bool)]
        loads = []
        for _, row in labelled.iterrows():
            name = _clean(row.get("label"))
            if name is None:
                continue
            amount = _num(row.get("amount"))
            if amount is not None and amount <= 0:
                continue
            rate, unit = availability.clinical_rate(name, _num(row.get("rate")), _clean(row.get("rateuom")))
            running = bool(row["_running"])
            offset = int(row["_offset"])
            # A span has no store stamp the audit could hold against it: it is admitted
            # on its start (StayClock.clip_spans), so none is passed.
            clock.record("CurrentTherapy", name, offset, "context",
                         store_offset=None if row["_span"] else _store(row))
            entry = {
                "drug": name,
                "running": running,
                "rate": None if rate is None else f"{dose_text(rate)} {unit or ''}".strip(),
                # The row's total covers its whole span, so it is known only once it ended.
                "amount": None if running or amount is None
                          else f"{dose_text(amount)} {_clean(row.get('amountuom')) or ''}".strip(),
                "offset": offset,
                "when": format_offset(offset),
                "ended": None if running or not row["_span"] else format_offset(int(row["_end"])),
                # why a span ended, as MetaVision records it and the Oracle reads it: "Changed" (a new row at every
                # change of rate or dose), "FinishedRunning", "Stopped", "Paused", "Flushed" (2026-12-07: until then
                # every one printed "stopped", a rate change too)
                "status": None if running or not row["_span"] else _clean(row.get("statusdescription")),
            }
            if running:
                entry.update(_running_now(row, name, rate, unit, _console_minute(row["_offset"]),
                                          ended, clock.context_cutoff))
                loads.append((name, rate, unit))
            # two identical rows are two lines (carriers side by side); the renderer counts
            # them ("x2") as the console lists both (parity check 2026-10-30)
            out["infusions"].append(entry)
        out["vasopressor_load"] = availability.norepinephrine_equivalents(loads)

    return out


def dose_text(value) -> str:
    """A rate or amount as CurrentTherapy prints it: three significant digits, whole numbers from 100 up
    ("49.274" -> "49.3", "308.295" -> "308", "0.203" and "0.005" as they are). MetaVision computes rates and
    amounts from the pump to five or six digits that no one reads (2026-12-06); the console prints them as
    ``mimic_availability.number_text`` does."""
    x = float(value)
    if x == 0 or not np.isfinite(x):
        return f"{x:g}"
    digits = max(0, 2 - int(np.floor(np.log10(abs(x)))))
    return str(int(round(x))) if digits == 0 else f"{round(x, digits):.{digits}f}".rstrip("0").rstrip(".")


def _console_minute(offset) -> float:
    """An offset as the physician console stores it (``extract._minutes``, 0.1 min), so a
    running infusion's time and volume so far read the same in both arms to the minute."""
    return round(float(offset), 1)


def _run_start(row, ended) -> float:
    """Where the run a running row continues began: MetaVision opens a new row at every change of rate or dose
    (status "Changed") and a new bag or order may follow without a gap, so back-to-back rows of the same item (the
    next starting within a minute of the last one's end) are one run (fresh review, 2026-12-07: until then a
    norepinephrine running for nine hours read "running since" its last rate change, in 371 of the 649 official
    agent windows with a running infusion)."""
    start = float(row["_offset"])
    if ended is None or ended.empty or "itemid" not in ended.columns:
        return start
    same = ended[ended["itemid"] == row["itemid"]]
    while True:
        before = same[(same["_offset"] < start) & ((same["_end"] - start).abs() <= 1)]
        if before.empty:
            return start
        start = float(before["_offset"].min())


def _running_now(row, name, rate, unit, start, ended, cutoff) -> dict:
    """What a row running at the cutoff shows besides its rate (mimic_availability): how
    long it has run, how the rate got there, a fluid's volume so far, or - without a rate -
    the dose it was started with. Never its end, total or end status. How long it has run
    counts from the start of the run (:func:`_run_start`), the row's own start then follows."""
    began = _run_start(row, ended)
    out = {"running_for": format_span(cutoff - min(began, start))}
    if began < start - 1:
        out["run_since"] = format_offset(int(began))
    if rate is None:
        start_dose = _num(row.get("originalamount"))
        if start_dose is not None and start_dose > 0:
            # to 4 decimals as the console's payload stores it, printed to three significant digits
            out["as_started"] = (f"{dose_text(round(start_dose, 4))} "
                                 f"{_clean(row.get('amountuom')) or ''}").strip()
        return out
    # one drug of one order across its rate changes (MetaVision's linkorderid, which the drug
    # shares with its diluent); carrier lines of one fluid run side by side under one itemid
    # and must not be read as one trend
    same = ended[ended["itemid"] == row["itemid"]] if "itemid" in ended.columns else ended.iloc[0:0]
    if "linkorderid" in same.columns and _num(row.get("linkorderid")) is not None:
        same = same[same["linkorderid"] == row["linkorderid"]]
    segments = [(start, None, rate)] + [
        (_console_minute(r["_offset"]), _console_minute(r["_end"]),
         availability.clinical_rate(name, _num(r.get("rate")), _clean(r.get("rateuom")))[0])
        for _, r in same.iterrows() if _num(r.get("rate")) is not None]
    trend = availability.rate_trend(segments, cutoff)
    if trend.get("previous") is not None:
        out["trend"] = {"direction": "up" if trend["previous"] < rate else "down",
                        "previous": f"{dose_text(trend['previous'])} {unit or ''}".strip(),
                        "changed": format_offset(trend["since"])}
    if trend.get("max", rate) > rate:
        out.setdefault("trend", {})["max_6h"] = f"{dose_text(trend['max'])} {unit or ''}".strip()
    so_far = availability.given_so_far_ml(rate, unit, start, cutoff)
    if so_far is not None:
        out["so_far"] = f"{so_far:.0f} mL"
    return out


# --------------------------------------------------------------------------
# Respiratory support and fluids
# --------------------------------------------------------------------------


#: Levels of respiratory support, highest first (2026-12-07: whether it is intubation, NIV or something else
#: matters most, and so does the course, spontaneous -> NIV -> intubation). An O2 delivery device charting of several
#: values at one minute is read at its highest level; "other" only when nothing else is charted with it. The status
#: itself comes from the ventilation episodes first (fetch_respiratory_support); a device never makes a patient
#: ventilated, and a ventilator setting never sets the status.
SUPPORT_LEVELS = ("ventilator", "endotracheal tube", "tracheostomy", "T-piece", "NIV mask",
                  "high-flow nasal cannula", "conventional oxygen", "room air", "other")
#: O2 Delivery Device(s) as charted (MetaVision 226732, CareVue 467/468; stripped, case-folded) -> level. Every value
#: charted in MIMIC-III is listed (2026-12-07); one not listed ("Other", "Other/Remarks", "Hut") reads as "other".
#: "Trach mask" is a tracheostomy breathing on its own, not an invasive airway on a ventilator (until 2026-12-07 its
#: "trach" made the patient "intubated and mechanically ventilated"). CareVue's "Ventilator" says ventilated, not how.
O2_DEVICE_LEVEL = {
    "endotracheal tube": "endotracheal tube",
    "tracheostomy tube": "tracheostomy", "trach mask": "tracheostomy",
    "t-piece": "T-piece",
    "bipap mask": "NIV mask", "cpap mask": "NIV mask",
    "high flow nasal cannula": "high-flow nasal cannula", "vapotherm": "high-flow nasal cannula",
    "nasal cannula": "conventional oxygen", "cannula": "conventional oxygen", "face tent": "conventional oxygen",
    "aerosol-cool": "conventional oxygen", "high flow neb": "conventional oxygen", "hi flow neb": "conventional oxygen",
    "heated neb": "conventional oxygen", "ultrasonic neb": "conventional oxygen", "vapomist": "conventional oxygen",
    "non-rebreather": "conventional oxygen", "venti mask": "conventional oxygen",
    "medium conc mask": "conventional oxygen", "hood": "conventional oxygen", "transtrachealcat": "conventional oxygen",
    "none": "room air",
    "ventilator": "ventilator",
}
#: Levels with an artificial airway in place.
AIRWAY_LEVELS = ("endotracheal tube", "tracheostomy", "T-piece")
#: The settings and readings of a ventilator, in the order printed; FiO2 and the oxygen flow belong to whatever
#: delivers the oxygen and are printed with it.
VENTILATOR_CONCEPTS = ("Ventilator mode", "PEEP", "Tidal volume (set)", "Tidal volume (observed)",
                       "Peak inspiratory pressure", "Plateau pressure", "Mean airway pressure")
OXYGEN_CONCEPTS = ("FiO2", "Oxygen flow")
#: Two ventilation rows of one kind that overlap or meet within this many minutes are one episode (MetaVision doubles or
#: splits some: 173 of 10,369 invasive rows, 2026-12-07).
EPISODE_JOIN_MINUTES = 1
#: A device charted this many minutes before a ventilation episode began belongs to it when it is that episode's
#: airway or mask (the charting often precedes the row's start by a few minutes).
EPISODE_LEAD_MINUTES = 60
#: An extubation charted up to this many minutes before the end of the last invasive episode is that episode's end
#: (MetaVision, 2026-12-07: of the extubations within two hours of an episode's end, 90 % lie within -6 to +9 minutes).
EXTUBATION_MATCH_MINUTES = 120


#: The ventilator and oxygen values RespiratorySupport tabulates (2026-12-03, information parity): every item
#: the LightGBM model reads as a 24-hour course (lightgbm_deterioration_model/features/scripts/build_chartvitals.py:
#: last value, lowest, highest, mean and change), header and unit as printed. Temperature, the model's other charted
#: course, is in Vitals.
VENT_TABLE_ITEMS: tuple[tuple[int, str], ...] = (
    (223835, "FiO2 %"), (223834, "O2 L/min"), (227287, "O2 add. L/min"),
    (220339, "PEEP set"), (224700, "PEEP total"),
    (224684, "Vt set"), (224685, "Vt"), (224686, "Vt spont"), (224687, "MV L/min"),
    (224688, "RR set"), (224690, "RR total"), (224689, "RR spont"), (224701, "PS"),
    (224695, "Ppeak"), (224696, "Pplat"), (224697, "Pmean"),
)
#: How far back the table reaches: the stay so far (None; 26 h until 2026-12-06, the 24 hours of the LightGBM model's
#: call at t and of its three calls before). The Oracle reads every ventilator value of the stay.
VENT_TABLE_MINUTES: Optional[int] = None


def fetch_ventilator_table(stay, clock: StayClock) -> dict:
    """Every ventilator and oxygen value charted in this stay and stored by the cutoff, by charting minute.

    Among them the rows the LightGBM model's 24-hour ventilator features are computed from, for its call at t and the
    three before: the agent reads the values themselves (FiO2 as a percentage, as the model reads it). Two values of
    one item at one minute are both kept.
    """
    out: dict[str, Any] = {"columns": [], "rows": [],
                           "hours": None if VENT_TABLE_MINUTES is None else VENT_TABLE_MINUTES // 60}
    chart = _drop_errors(stay.chart)
    if chart is None or chart.empty:
        return out
    ids = {i for i, _ in VENT_TABLE_ITEMS}
    rows = chart[chart["itemid"].astype("Int64").isin(ids)]
    rows = clock.clip(rows, "charttime", scope="result", store_col="storetime")
    if rows.empty:
        return out
    if VENT_TABLE_MINUTES is not None:
        rows = rows[rows["_offset"] > clock.context_cutoff - VENT_TABLE_MINUTES]
    rows = rows.copy()
    rows["_value"] = pd.to_numeric(rows.get("valuenum"), errors="coerce")
    rows = rows[rows["_value"].notna()]
    if rows.empty:
        return out
    fio2 = (rows["itemid"].astype(int) == 223835) & rows["_value"].between(0.21, 1.0)
    rows.loc[fio2, "_value"] = rows.loc[fio2, "_value"] * 100.0
    rows["_minute"] = rows["_offset"].astype(float).round().astype(int)
    present = set(rows["itemid"].astype(int))
    out["columns"] = [(i, label) for i, label in VENT_TABLE_ITEMS if i in present]
    for minute, block in rows.sort_values(["_minute", "itemid"]).groupby("_minute"):
        cells: dict[int, list[float]] = {}
        for item, value in zip(block["itemid"].astype(int), block["_value"]):
            if round(float(value), 2) not in cells.setdefault(item, []):
                cells[item].append(round(float(value), 2))
        out["rows"].append({"minute": int(minute), "values": cells})
    for item, block in rows.groupby(rows["itemid"].astype(int)):
        last = block.sort_values("_offset").iloc[-1]
        clock.record("RespiratorySupport", f"ventilator table {dict(VENT_TABLE_ITEMS)[item]}", int(last["_offset"]),
                     "context", store_offset=_store(last))
    return out


def _support_level(values) -> str:
    """The level of support of one O2 delivery device charting; several values at one minute: the highest."""
    levels = {O2_DEVICE_LEVEL.get(str(value).strip().casefold(), "other") for value in values}
    return next((level for level in SUPPORT_LEVELS if level in levels and level != "other"), "other")


def _device_chartings(concepts: pd.DataFrame) -> list[dict]:
    """Every O2 delivery device charting up to the cutoff, by minute: the values as charted and their level."""
    if concepts.empty:
        return []
    rows = concepts[concepts["concept"] == "O2 delivery device"]
    out = []
    for minute, block in rows.groupby(rows["_offset"].astype(float).map(int), sort=True):
        values = []
        for value in block["value"]:
            text = _clean(value)
            if text and text not in values:
                values.append(text)
        if values:
            out.append({"offset": float(minute), "values": values, "level": _support_level(values)})
    return out


def _ventilation_episodes(procedures, clock: StayClock) -> list[dict]:
    """Invasive and non-invasive ventilation episodes begun by the cutoff (PROCEDUREEVENTS_MV 225792 / 225794).

    A row is a span, admitted from its start (StayClock.clip_spans): one still running at the cutoff has no end here,
    and nothing may print its end or its duration. Rows of one kind that overlap or meet within
    EPISODE_JOIN_MINUTES are one episode.
    """
    out: list[dict] = []
    if procedures is None or procedures.empty:
        return out
    for kind, name in (("invasive", "invasive ventilation"), ("non-invasive", "non-invasive ventilation")):
        ids = set(items.PROCEDURE_ITEMIDS[name])
        rows = _drop_rewritten(procedures[procedures["itemid"].astype("Int64").isin(ids)])
        rows = clock.clip_spans(rows, "starttime", "endtime", store_col="storetime")
        if rows.empty:
            continue
        episodes: list[dict] = []
        for _, row in rows.sort_values("_offset").iterrows():
            start, running = float(row["_offset"]), bool(row["_running"])
            end = None if running else (float(row["_end_offset"]) if pd.notna(row["_end_offset"]) else start)
            clock.record("RespiratorySupport", name, int(start),
                         "context" if start <= clock.context_cutoff else "result",
                         store_offset=None if row["_span"] else _store(row))
            last = episodes[-1] if episodes else None
            if last is not None and (last["running"] or start <= last["end"] + EPISODE_JOIN_MINUTES):
                if running:
                    last["running"], last["end"] = True, None
                elif not last["running"]:
                    last["end"] = max(last["end"], end)
                continue
            episodes.append({"kind": kind, "start": start, "end": end, "running": running})
        out += episodes
    return sorted(out, key=lambda e: e["start"])


def _airway_events(procedures, clock: StayClock) -> list[dict]:
    """Intubations, extubations and tracheostomies recorded by the cutoff (one-minute entries, storetime rule)."""
    if procedures is None or procedures.empty:
        return []
    rows = procedures[procedures["itemid"].astype("Int64").isin(set(items.AIRWAY_EVENT_ITEMIDS))]
    rows = clock.clip_spans(_drop_rewritten(rows), "starttime", "endtime", store_col="storetime")
    out = []
    for _, row in (rows.sort_values("_offset").iterrows() if not rows.empty else ()):
        item, offset = int(row["itemid"]), float(row["_offset"])
        clock.record("RespiratorySupport", items.AIRWAY_EVENT_ITEMIDS[item], int(offset),
                     "context" if offset <= clock.context_cutoff else "result",
                     store_offset=None if row["_span"] else _store(row))
        out.append({"offset": offset, "itemid": item, "what": items.AIRWAY_EVENT_ITEMIDS[item]})
    return out


def _latest_settings(concepts: pd.DataFrame, names, lo: Optional[float] = None,
                     hi: Optional[float] = None) -> dict:
    """The latest usable value of each named concept charted in [lo, hi], in the order of ``names``: value and unit, or
    text, and the offset. FiO2 charted as a fraction is printed as a percentage, as the ventilator table prints it."""
    out: dict[str, dict] = {}
    if concepts.empty:
        return out
    rows = concepts[concepts["concept"].isin(names)]
    offsets = rows["_offset"].astype(float)
    if lo is not None:
        rows, offsets = rows[offsets >= lo], offsets[offsets >= lo]
    if hi is not None:
        rows = rows[offsets <= hi]
    for name in names:
        block = rows[rows["concept"] == name]
        for _, row in block.sort_values("_offset", ascending=False).iterrows():
            concept = items.concept_for(int(row["itemid"]))
            if concept is not None and concept.textual:
                text = _clean(row.get("value"))
                if text:
                    out[name] = {"text": text, "offset": float(row["_offset"])}
                    break
                continue
            value = _num(row.get("value_canonical"))
            if value is None:
                continue
            if name == "FiO2" and 0.21 <= value <= 1.0:
                value *= 100.0
            out[name] = {"value": round(value, 2), "unit": str(row.get("concept_unit") or ""),
                         "offset": float(row["_offset"])}
            break
    return out


def _in_episode(device: dict, episodes: list[dict]) -> bool:
    """Whether a device charting falls inside a ventilation episode (whose own airway or mask may be charted up to
    EPISODE_LEAD_MINUTES before it began)."""
    for episode in episodes:
        own = (episode["kind"] == "invasive" and device["level"] in AIRWAY_LEVELS) or \
              (episode["kind"] == "non-invasive" and device["level"] == "NIV mask")
        if device["offset"] < episode["start"] - (EPISODE_LEAD_MINUTES if own else 0):
            continue
        if episode["running"] or device["offset"] < episode["end"] or (own and device["offset"] <= episode["end"]):
            return True
    return False


def _episode_airway(episode: dict, devices: list[dict], concepts: pd.DataFrame,
                    events: list[dict]) -> Optional[dict]:
    """Through which airway a running invasive episode runs: a tracheostomy performed with no intubation after it;
    otherwise the latest of the airway charted as the O2 delivery device or as the ETT location (oral or nasal:
    endotracheal tube; stoma: tracheostomy) and an intubation, since shortly before the episode began."""
    trach = [e for e in events if e["itemid"] in items.TRACHEOSTOMY_ITEMIDS]
    intubations = [e for e in events if e["itemid"] in items.INTUBATION_ITEMIDS]
    if trach and not any(e["offset"] > trach[-1]["offset"] for e in intubations):
        return {"kind": "tracheostomy", "offset": trach[-1]["offset"], "source": "procedure", "text": trach[-1]["what"]}
    lo = episode["start"] - EPISODE_LEAD_MINUTES
    found = [(d["offset"], {"kind": d["level"], "offset": d["offset"], "source": "device",
                            "text": "; ".join(d["values"])})
             for d in devices if d["offset"] >= lo and d["level"] in ("endotracheal tube", "tracheostomy")]
    found += [(e["offset"], {"kind": "endotracheal tube", "offset": e["offset"], "source": "intubation",
                             "text": e["what"]}) for e in intubations if e["offset"] >= lo]
    if not concepts.empty:
        rows = concepts[(concepts["itemid"].astype(int) == 223838) & (concepts["_offset"].astype(float) >= lo)]
        for _, row in rows.iterrows():
            text = _clean(row.get("value")) or ""
            low = text.casefold()
            kind = "tracheostomy" if "stoma" in low else "endotracheal tube" if low.startswith(("oral", "nasal")) else None
            if kind:
                found.append((float(row["_offset"]), {"kind": kind, "offset": float(row["_offset"]),
                                                      "source": "ETT location", "text": text}))
    return max(found, key=lambda f: f[0])[1] if found else None


def fetch_respiratory_support(stay, clock: StayClock) -> dict:
    """Respiratory support at the cutoff, said outright, and its course so far.

    The status (2026-12-07: whether it is intubation, NIV or something else matters most, and so does the
    course; until then any ventilator value ever charted, any 'trach' among the devices, or an intubation without an
    extubation made a patient "intubated and mechanically ventilated": 149 of 360 agent windows, 59 with invasive
    ventilation running), in this order:

    1. an invasive ventilation episode (PROCEDUREEVENTS_MV) running at the cutoff: invasive ventilation, with the
       airway it runs through;
    2. a non-invasive ventilation episode running: non-invasive ventilation, with its mask;
    3. an intubation with no extubation or tracheostomy since and no episode running: airway unclear - unless an
       oxygen device charted after the intubation rules a tube out (room air, conventional oxygen, high-flow nasal
       cannula, an NIV mask), then 4 with that said;
    4. otherwise the latest O2 delivery device charting that still stands (not one charted before an intubation, an
       airway charted by an extubation or the end of an invasive episode, any other device charted more than an hour
       before them, or an NIV mask charted by the end of an NIV episode):
       room air, conventional oxygen, high-flow nasal cannula, a tracheostomy breathing on its own, an NIV mask with no
       NIV episode recorded, CareVue's "Ventilator"; an endotracheal tube or T-piece with no extubation since is
       airway unclear;
    5. nothing charted: not documented.

    Ventilator settings never set the status: those of a running episode are its settings, those charted during an
    episode that has ended are that episode's last settings, never current ones. ``course``: the episodes, the airway
    events and the changes in the level of support, oldest first; an episode still running has no end.
    """
    cutoff = float(clock.context_cutoff)
    out: dict[str, Any] = {"status": "not documented", "reason": None, "level": None, "cutoff": cutoff,
                           "episode": None, "also_running": None, "last_ended": None, "last_invasive_end": None,
                           "airway": None,
                           "device": None, "intubation": None, "extubation": None, "tracheostomy": None,
                           "oxygen": {}, "settings": {}, "settings_basis": None, "settings_episode": None,
                           "no_extubation_after": None, "course": [], "events": {}}
    chart = _drop_errors(stay.chart)
    procedures = getattr(stay, "procedure_mv", None)
    carevue = str(getattr(stay, "dbsource", "") or "").strip().lower() == "carevue"
    concepts = pd.DataFrame()
    if chart is not None and not chart.empty:
        wanted = {i for concept in items.RESPIRATORY_CONCEPTS for i in concept.itemids}
        rows = clock.clip(chart[chart["itemid"].astype("Int64").isin(wanted)], "charttime", scope="result",
                          store_col="storetime")
        if not rows.empty:
            concepts = items.normalise(rows)
            concepts = concepts[concepts["concept"].notna()]
            for name, block in concepts.groupby("concept"):
                latest = block.sort_values("_offset").iloc[-1]
                offset = int(latest["_offset"])
                clock.record("RespiratorySupport", str(name), offset,
                             "context" if offset <= clock.context_cutoff else "result", store_offset=_store(latest))
    episodes = _ventilation_episodes(procedures, clock)
    events = _airway_events(procedures, clock)
    devices = _device_chartings(concepts)
    if concepts.empty and not episodes and not events:
        clock.record("RespiratorySupport", "respiratory support", None, "denied")
        return out

    intubations = [e for e in events if e["itemid"] in items.INTUBATION_ITEMIDS]
    extubations = [e for e in events if e["itemid"] in items.EXTUBATION_ITEMIDS]
    tracheostomies = [e for e in events if e["itemid"] in items.TRACHEOSTOMY_ITEMIDS]
    last_intubation = intubations[-1] if intubations else None
    last_extubation = extubations[-1] if extubations else None
    for name, group in (("intubation", intubations), ("extubation", extubations), ("tracheostomy", tracheostomies)):
        if group:
            out["events"][name] = format_offset(group[-1]["offset"])
    out["extubation"] = last_extubation

    # the course: episodes, airway events, and the device charted wherever the level of support changed
    course: list[dict] = []
    for episode in episodes:
        entry = {"offset": episode["start"], "order": 4, "type": "start", "kind": episode["kind"]}
        if episode["kind"] == "non-invasive":
            masks = [d for d in devices if d["level"] == "NIV mask"
                     and d["offset"] >= episode["start"] - EPISODE_LEAD_MINUTES
                     and (episode["running"] or d["offset"] <= episode["end"])]
            if masks:
                entry["mask"] = masks[0]["values"]
        else:
            # invasive ventilation again after an extubation, with no intubation charted and no episode between
            before = [e for e in extubations if e["offset"] < episode["start"]]
            if before and not any(before[-1]["offset"] < e["offset"] <= episode["start"] + EPISODE_LEAD_MINUTES
                                  for e in intubations) \
                    and not any(before[-1]["offset"] < other["start"] < episode["start"] for other in episodes
                                if other["kind"] == "invasive"):
                entry["after_extubation"] = before[-1]["offset"]
        course.append(entry)
        if not episode["running"]:
            course.append({"offset": episode["end"], "order": 0, "type": "end", "kind": episode["kind"],
                           "lasted": episode["end"] - episode["start"]})
    last_extubated = None
    for event in events:
        entry = {"offset": event["offset"], "type": "event", "what": event["what"]}
        if event["itemid"] in items.EXTUBATION_ITEMIDS:
            entry["order"], last_extubated = 1, event
        elif event["itemid"] in items.INTUBATION_ITEMIDS:
            entry["order"] = 2
            if last_extubated is not None:
                entry["after_extubation"] = last_extubated["offset"]
            last_extubated = None
        else:
            entry["order"] = 3
        course.append(entry)
    previous = None
    for device in devices:
        if _in_episode(device, episodes):
            previous = None
            continue
        if device["level"] != previous:
            course.append({"offset": device["offset"], "order": 5, "type": "device", "values": device["values"],
                           "level": device["level"]})
        previous = device["level"]
    out["course"] = sorted(course, key=lambda c: (c["offset"], c["order"]))

    episode_settings = ("Ventilator mode", "FiO2", "PEEP", "Tidal volume (set)", "Tidal volume (observed)",
                        "Peak inspiratory pressure", "Plateau pressure", "Mean airway pressure", "Oxygen flow")
    running = {e["kind"]: e for e in episodes if e["running"]}
    ended = [e for e in episodes if not e["running"]]
    out["last_ended"] = max(ended, key=lambda e: e["end"]) if ended else None
    out["last_invasive_end"] = max((e["end"] for e in ended if e["kind"] == "invasive"), default=None)
    if "invasive" in running:
        episode = running["invasive"]
        out.update(status="invasive ventilation", episode=episode, also_running=running.get("non-invasive"),
                   airway=_episode_airway(episode, devices, concepts, events))
        out.update(settings=_latest_settings(concepts, episode_settings, lo=episode["start"]), settings_basis="episode")
        return out
    if "non-invasive" in running:
        episode = running["non-invasive"]
        masks = [d for d in devices if d["level"] == "NIV mask" and d["offset"] >= episode["start"] - EPISODE_LEAD_MINUTES]
        out.update(status="non-invasive ventilation", episode=episode, device=masks[-1] if masks else None)
        out.update(settings=_latest_settings(concepts, episode_settings, lo=episode["start"]), settings_basis="episode")
        return out

    # no episode running: the airway events and the latest device that still stands
    invasive_ends = [e["end"] for e in ended if e["kind"] == "invasive"]
    niv_ends = [e["end"] for e in ended if e["kind"] == "non-invasive"]

    def stands(device: dict) -> bool:
        """Whether a device charting still describes the patient. Not one charted before the last intubation (at its
        minute: unless it is the airway); not an airway charted by the last extubation or the end of the last invasive
        episode, nor any other device charted more than EPISODE_LEAD_MINUTES before them (one charted just before is
        what the patient was extubated to: the episode's end is often charted a little late); not an NIV mask charted
        by the end of the last NIV episode."""
        at, airway = device["offset"], device["level"] in AIRWAY_LEVELS
        if last_intubation is not None and (at < last_intubation["offset"]
                                            or (at == last_intubation["offset"] and not airway)):
            return False
        for mark in (max(invasive_ends, default=None), last_extubation and last_extubation["offset"]):
            if mark is not None and (at <= mark if airway else at < mark - EPISODE_LEAD_MINUTES):
                return False
        return not (device["level"] == "NIV mask" and niv_ends and at <= max(niv_ends))

    device = devices[-1] if devices and stands(devices[-1]) else None
    trach_device = [d for d in devices if d["level"] == "tracheostomy"]
    tracheostomy = None
    if tracheostomies and not (last_intubation and last_intubation["offset"] > tracheostomies[-1]["offset"]):
        tracheostomy = {"offset": tracheostomies[-1]["offset"], "source": "procedure", "text": tracheostomies[-1]["what"]}
    elif trach_device and not (last_intubation and last_intubation["offset"] > trach_device[-1]["offset"]):
        tracheostomy = {"offset": trach_device[-1]["offset"], "source": "device",
                        "text": "; ".join(trach_device[-1]["values"])}
    out["tracheostomy"] = tracheostomy
    tube_open = (last_intubation is not None and tracheostomy is None
                 and (last_extubation is None or last_extubation["offset"] < last_intubation["offset"]))
    if tube_open and (device is None or device["level"] in AIRWAY_LEVELS + ("ventilator", "other")):
        out.update(status="airway unclear", reason="intubation", intubation=last_intubation["offset"], device=device)
    elif device is not None:
        if tube_open:
            out["no_extubation_after"] = last_intubation["offset"]
        level = device["level"]
        out.update(device=device, level=level)
        if level in ("endotracheal tube", "T-piece"):
            # a T-piece on a tracheostomy, or a tube charted before the tracheostomy was made
            if tracheostomy is not None and (level == "T-piece" or tracheostomy["offset"] >= device["offset"]):
                out.update(status="spontaneous breathing", level="tracheostomy")
            else:
                out.update(status="airway unclear", reason="tube")
        elif level == "tracheostomy":
            out["status"] = "spontaneous breathing"
        elif level == "NIV mask":
            out["status"] = "NIV mask without episode"
        elif level == "ventilator":
            out.update(status="ventilator, kind not recorded", reason="device")
        elif level == "other":
            out.update(status="airway unclear", reason="other device")
        else:
            out["status"] = "spontaneous breathing"
        # FiO2 and flow charted since the current level of support began
        start = device["offset"]
        for earlier in reversed(devices[:-1]):
            if earlier["level"] != level or not stands(earlier):
                break
            start = earlier["offset"]
        out["oxygen"] = _latest_settings(concepts, OXYGEN_CONCEPTS, lo=start)
    elif tracheostomy is not None:
        out.update(status="spontaneous breathing", level="tracheostomy")
    elif last_extubation is not None and (not invasive_ends or
                                          last_extubation["offset"] >= max(invasive_ends) - EXTUBATION_MATCH_MINUTES):
        out.update(status="spontaneous breathing", reason="extubated")
    elif invasive_ends:
        out.update(status="airway unclear", reason="episode ended")
    elif niv_ends:
        out.update(status="spontaneous breathing", reason="NIV ended")

    # ventilator settings: never current here; the last of an ended episode, or charted outside any episode
    vent = concepts[concepts["concept"].isin(VENTILATOR_CONCEPTS)] if not concepts.empty else concepts
    if not vent.empty:
        last = float(vent["_offset"].astype(float).max())
        within = next((e for e in reversed(ended) if e["start"] <= last <= e["end"]), None)
        if within is not None:
            out.update(settings=_latest_settings(concepts, episode_settings, lo=within["start"], hi=within["end"]),
                       settings_basis="ended episode", settings_episode=within)
        elif carevue:
            out.update(settings=_latest_settings(concepts, episode_settings), settings_basis="carevue")
        else:
            since = max((e["end"] for e in ended if e["end"] <= last), default=None)
            out.update(settings=_latest_settings(concepts, VENTILATOR_CONCEPTS, lo=since),
                       settings_basis="outside episode")
        if out["status"] == "not documented":
            out.update(status="ventilator, kind not recorded" if out["settings_basis"] == "carevue"
                       else "airway unclear", reason="settings only")
    return out


def fetch_respiratory_entries(stay, clock: StayClock) -> dict:
    """The unmapped Respiratory chart items (D_ITEMS category, the Oracle's supplement) that NursingAssessment does
    not print: ventilator details, inhalers, airway history, weaning trials; set-points, alarm limits and equipment
    apart; and the ventilator mode, whose changes no table shows. Each when first charted and whenever it changed
    (since 2026-12-06)."""
    out: dict[str, Any] = {"entries": [], "settings": []}
    chart = _drop_errors(stay.chart)
    if chart is None or chart.empty:
        return out
    rows = clock.clip(chart, "charttime", scope="assessment", store_col="storetime")
    if rows.empty:
        return out
    rows = _labelled_chart(stay, rows)
    rows = rows[rows["label"].notna()]
    text_ids = {i for c in items.RESPIRATORY_CONCEPTS if c.name in RESPIRATORY_TEXT_CONCEPTS for i in c.itemids}
    rows = rows[_supplement_rows(stay, rows, (RESPIRATORY_CATEGORY,))
                | rows["itemid"].astype("Int64").isin(text_ids).to_numpy()]
    if rows.empty:
        return out
    setting = rows["label"].astype(str).map(_is_setting)
    for key, part in (("entries", rows[~setting]), ("settings", rows[setting])):
        log, used = _change_log(part)
        out[key] = log
        if used:
            listed = part.loc[used]
            store = listed["_store_offset"].dropna()
            clock.record("RespiratorySupport", f"respiratory {key}", int(listed["_offset"].max()), "assessment",
                         store_offset=None if store.empty else store.max())
    return out


def fetch_admission_form(stay, clock: StayClock) -> list[dict]:
    """The nurses' admission history (D_ITEMS category Adm History/FHPA, the Oracle's supplement): each item when
    first charted and whenever it changed (since 2026-12-06)."""
    chart = _drop_errors(stay.chart)
    if chart is None or chart.empty:
        return []
    rows = clock.clip(chart, "charttime", scope="assessment", store_col="storetime")
    if rows.empty:
        return []
    rows = _labelled_chart(stay, rows)
    rows = rows[rows["label"].notna()]
    rows = rows[_supplement_rows(stay, rows, (ADMISSION_FORM_CATEGORY,))]
    if rows.empty:
        return []
    log, used = _change_log(rows)
    if used:
        listed = rows.loc[used]
        store = listed["_store_offset"].dropna()
        clock.record("Background", "nursing admission history", int(listed["_offset"].max()), "assessment",
                     store_offset=None if store.empty else store.max())
    return log


def fetch_fluid_balance(stay, clock: StayClock) -> dict:
    """Urine, the other outputs, and what has gone in.

    Three things a physician reads together and this tool used to answer with one
    (2026-09-16 - it was starred as thin, and its rate was wrong):

    * **The rate is per hour covered, not per hour between entries.** An output
      row is the volume since the last measurement, so three hourly entries
      describe three hours of urine, not the two hours that separate the first
      from the last. The old figure divided by the gap and overstated the rate by
      half.
    * **Per kilogram**, where a weight is charted, because 40 mL/h means one thing
      at 50 kg and another at 110 kg.
    * **Intake**, from the infusion tables, so a balance can be read at all. Only
      what was charted as given counts; oral intake is not recorded here.
    """
    out: dict[str, Any] = {"urine": None, "outputs": [], "intake": None, "weight_kg": None}

    chart = _drop_errors(stay.chart)
    if chart is not None and not chart.empty:
        wanted = {i for c in items.ANTHROPOMETRIC_CONCEPTS if c.name == "Weight"
                  for i in c.itemids}
        rows = chart[chart["itemid"].astype("Int64").isin(wanted)]
        rows = clock.clip(rows, "charttime", scope="result", store_col="storetime")
        if not rows.empty:
            values = pd.to_numeric(items.normalise(rows)["value_canonical"],
                                   errors="coerce").dropna()
            if not values.empty:
                out["weight_kg"] = round(float(values.iloc[-1]), 1)

    # What went in: volumes only, from either era's infusion table. A row still
    # running counts what the pump showed: its rate times the time elapsed
    # (mimic_availability.given_so_far_ml) - MetaVision opens a new row at every rate
    # change. Its total and end lie after the cutoff and are not read (2026-10-30); a
    # running row without a mL/hour rate counts once it has ended.
    intake_ml, contributors = 0.0, {}
    rows = _given_rows(stay, clock)
    if not rows.empty and "amountuom" in rows.columns:
        rows = _labelled_chart(stay, rows)
        amount = pd.to_numeric(rows.get("amount"), errors="coerce")
        unit = rows["amountuom"].astype(str).str.casefold()
        millilitres = amount.where(unit.eq("ml"), amount * 1000).where(unit.isin(["ml", "l"]))
        so_far = pd.Series([availability.given_so_far_ml(_num(r), _clean(u), s, clock.context_cutoff)
                            for r, u, s in zip(rows.get("rate", pd.Series(index=rows.index, dtype=float)),
                                               rows.get("rateuom", pd.Series(index=rows.index, dtype=object)),
                                               rows["_offset"])], index=rows.index, dtype=float)
        rows = rows.assign(_ml=millilitres.where(~rows["_running"], so_far.where(millilitres.notna())))
        volumes = rows[rows["_ml"].notna()]
        if not volumes.empty:
            intake_ml += float(volumes["_ml"].sum())
            for label, block in volumes.groupby(volumes["label"].astype(str)):
                contributors[label] = contributors.get(label, 0.0) + float(block["_ml"].sum())
            clock.record("FluidBalance", "intake", int(volumes["_offset"].max()), "result")
    if intake_ml:
        out["intake"] = {
            "total_ml": round(intake_ml),
            "top": [{"label": label, "ml": round(volume)}
                    for label, volume in sorted(contributors.items(),
                                                key=lambda kv: -kv[1])[:4]],
        }

    output = stay.output
    if output is None or output.empty:
        clock.record("FluidBalance", "fluid balance", None, "denied")
        return out
    admissible = clock.clip(output, "charttime", scope="result", store_col="storetime")
    if admissible.empty:
        clock.record("FluidBalance", "fluid balance", None, "denied")
        return out

    labelled = _labelled_chart(stay, admissible)
    urine = labelled[labelled["itemid"].astype("Int64").isin(set(items.URINE_OUTPUT_ITEMIDS))]
    if not urine.empty:
        urine = urine.sort_values("_offset")
        values = pd.to_numeric(urine["value"], errors="coerce")
        total = float(values.dropna().sum())
        offsets = urine["_offset"].astype(int).tolist()
        span_lo, span_hi = offsets[0], offsets[-1]
        gaps = [b - a for a, b in zip(offsets, offsets[1:]) if b > a]
        # Each row measures the volume since the last one, so the first row covers
        # a period of its own: the median gap is the best estimate of it.
        typical = sorted(gaps)[len(gaps) // 2] if gaps else 60
        covered = (span_hi - span_lo) + typical
        store = urine["_store_offset"].dropna()
        clock.record(
            "FluidBalance", "urine output", span_hi, "result",
            store_offset=None if store.empty else store.max(),
        )
        per_hour = round(total / (covered / 60.0), 1) if covered else None
        # The hour up to the cutoff, its start included. No entry in it is not 0 mL (fresh review, 2026-12-07):
        # an hourly entry is often stored after the hour it measures (mimic_clock: chart rows median 14 min), and
        # until then "In the last hour: 0 mL" read as anuria. The latest entry says how far the charting has got.
        in_last_hour = (urine["_offset"] >= clock.context_cutoff - 60) & values.notna()
        last_hour = float(values[in_last_hour].sum()) if in_last_hour.any() else None
        latest = urine[values.notna()].iloc[-1] if values.notna().any() else None
        out["urine"] = {
            "total_ml": total,
            "n_records": int(values.notna().sum()),
            "from": format_offset(span_lo),
            "to": format_offset(span_hi),
            "covered_minutes": int(covered),
            "ml_per_hour": per_hour,
            "ml_per_kg_per_hour": (
                round(per_hour / out["weight_kg"], 2)
                if per_hour is not None and out.get("weight_kg") else None
            ),
            "last_hour_ml": last_hour,
            "latest_ml": None if latest is None else float(pd.to_numeric(latest["value"], errors="coerce")),
            "latest_offset": None if latest is None else int(latest["_offset"]),
            "latest_when": None if latest is None else format_offset(int(latest["_offset"])),
        }

    others = labelled[~labelled["itemid"].astype("Int64").isin(set(items.URINE_OUTPUT_ITEMIDS))]
    for label, block in others.groupby("label"):
        values = pd.to_numeric(block["value"], errors="coerce").dropna()
        if values.empty:
            continue
        out["outputs"].append(
            {
                "label": str(label),
                "total": float(values.sum()),
                "unit": _clean(block.iloc[0].get("valueuom")),
                "n": int(len(values)),
            }
        )
    out["outputs"] = sorted(out["outputs"], key=lambda item: -item["total"])
    # Every output entry with its time (since 2026-12-06; the Oracle reads each OUTPUTEVENTS row), oldest first.
    entries: dict[int, list[str]] = {}
    for _, row in labelled.sort_values("_offset", kind="stable").iterrows():
        value = _num(row.get("value"))
        if value is None:
            continue
        unit = _clean(row.get("valueuom")) or ""
        entries.setdefault(int(row["_offset"]), []).append(f"{row['label']}: {value:g}{(' ' + unit) if unit else ''}")
    out["entries"] = [{"offset": o, "when": format_offset(o), "findings": f} for o, f in sorted(entries.items())]
    if entries:
        store = labelled["_store_offset"].dropna() if "_store_offset" in labelled else pd.Series(dtype=float)
        clock.record("FluidBalance", "output entries", max(entries), "result",
                     store_offset=None if store.empty else store.max())
    return out

# --------------------------------------------------------------------------
# Notes and imaging
# --------------------------------------------------------------------------

#: Note categories that describe the admission rather than its conclusion.
#: ``Discharge summary`` is excluded unconditionally: it is written after the
#: outcome is known. Those of earlier admissions are another matter and come
#: from :func:`fetch_prior_summaries` (since 2026-12-07).
ADMISSIBLE_NOTE_CATEGORIES = (
    "Radiology", "ECG", "Echo", "Physician", "Nursing", "Nursing/other",
    "Respiratory", "General", "Consult", "Rehab Services", "Nutrition",
)

WITHHELD_NOTE_CATEGORIES = ("Discharge summary", "Social Work", "Case Management", "Pharmacy")


def note_category(frame: pd.DataFrame) -> pd.Series:
    """``NOTEEVENTS.category`` right-padded, as the database actually stores it.

    Three of the fifteen values carry a trailing space - ``'Physician '``,
    ``'Respiratory '`` and ``'Case Management '`` - and nothing in the schema
    says so.  The constants above are written the way a person writes them, so
    every comparison has to strip first.  Without this, a request for
    ``"Physician"`` matched no rows and returned an empty, plausible-looking
    result: physician notes are the longest category in the database at roughly
    7,100 characters a note, and they were silently absent from every narrative
    fetch.
    """
    return frame["category"].astype(str).str.strip()


def notes_available(stay) -> bool:
    note = getattr(stay, "note", None)
    return note is not None and not note.empty


def fetch_notes(
    stay,
    clock: StayClock,
    categories: Optional[Iterable[str]] = None,
    query: Optional[str] = None,
    limit: Optional[int] = None,
    tool: str = "Notes",
) -> dict:
    """Free-text notes inside the window.

    The tool the whole port is motivated by, and the one the demo cannot serve.
    ``NOTEEVENTS`` in the MIMIC-III demo is a header-only file: 0 rows, for all
    100 patients.  The full credentialed release carries roughly 2 million
    notes including radiology reports, ECG and echo reports and nursing
    narrative, and this function reads them unchanged - the only difference
    between the two is which file ``MIMIC3_DIR`` points at.

    This admission's ``Discharge summary`` is never returned, in any mode: it is written after the
    admission ended (an earlier admission's: :func:`fetch_prior_summaries`). Which notes are readable at the cutoff - storetime, date-only
    notes, radiology turnaround - is :func:`_admitted_notes`.
    """
    if not notes_available(stay):
        clock.record(tool, "notes", None, "denied")
        if "note" in getattr(stay, "absent_tables", ()):
            reason = (
                "NOTEEVENTS is absent from this extract, so no free-text note can "
                "be served for any patient."
            )
        elif "note" in getattr(stay, "empty_tables", ()):
            reason = (
                "This MIMIC-III extract contains no free-text notes. The "
                "clinical-database demo ships NOTEEVENTS as a header-only file. "
                "Radiology reports, ECG and echo reports and nursing narrative "
                "exist only in the credentialed full release."
            )
        else:
            # The extract has notes; this admission has none at all. Until 2026-12-06 the tool said so ("a real
            # absence for this patient, not a missing data source"): a statement about the whole admission, its
            # future included, and not always true (MIMIC-III lacks the physician and nursing notes of some
            # stretches). It now reads as a stay with no note yet.
            return {"available": True, "notes": [], "n_matched": 0, "pending": []}
        return {"available": False, "reason": reason, "notes": []}

    admissible, pending = _admitted_notes(stay, clock, categories)
    for study in pending:
        # The study itself was known; its report was not back yet.
        clock.record(tool, f"{study['description'] or 'study'} (report pending)",
                     study["offset"], "context")
    if admissible.empty:
        clock.record(tool, query or "notes", None, "denied")
        return {"available": True, "notes": [], "n_matched": 0, "pending": pending}

    # One note, one entry: MIMIC-III stores every save of a note as its own row -
    # same category, description and charted time, a later store time and a
    # longer text (one progress note can be saved several times over hours).
    # The reader gets the latest save the boundary admits, as the chart would
    # show it; before 2026-09-24 each save took a slot of ``limit``.
    order = [c for c in ("_store_offset", "row_id") if c in admissible.columns]
    admissible = admissible.sort_values(order, na_position="first") if order else admissible
    # Keyed on trimmed text (NOTEEVENTS.category is right-padded on some rows)
    # and on the charted time alone: a save made after midnight carries the next
    # day as its chartdate, so the date only identifies notes that have no time.
    when = (admissible["charttime"].astype(str).where(admissible["charttime"].notna(),
                                                      admissible.get("chartdate").astype(str))
            if "charttime" in admissible.columns and "chartdate" in admissible.columns
            else admissible.get("charttime", admissible.get("chartdate")).astype(str))
    # Only a note with a store time is saved again and again (nursing, physician and the like). A row without one
    # (radiology, ECG, echo) is a document of its own: two radiology reports of one study share description and
    # charted time, and the ECG tracings of a day share their date; until 2026-12-06 they were taken for saves of one
    # note and only the last row was shown (parity check against the Oracle, which reads every row).
    if "storetime" in admissible.columns and "row_id" in admissible.columns:
        when = when.where(admissible["storetime"].notna(), when + "#" + admissible["row_id"].astype(str))
    admissible = admissible.assign(_k_when=when, **{
        f"_k_{c}": admissible[c].astype(str).str.strip().str.casefold()
        for c in ("category", "description") if c in admissible.columns})
    key = [c for c in ("_k_category", "_k_description", "_k_when") if c in admissible.columns]
    saves = admissible.groupby(key, dropna=False)["text"].transform("size") if key else 1
    admissible = admissible.assign(_saves=saves)
    if key:
        admissible = admissible.drop_duplicates(subset=key, keep="last")

    if query:
        terms = [t for t in str(query).casefold().split() if len(t) > 2]
        if terms:
            text = admissible["text"].astype(str).str.casefold()
            score = sum(text.str.count(term) for term in terms)
            admissible = admissible.assign(_score=score)
            admissible = admissible[admissible["_score"] > 0].sort_values(
                ["_score", "_offset"], ascending=[False, False]
            )
    else:
        # Newest first, as the tool promises: the limit keeps the latest notes,
        # not the first rows of the table.
        admissible = admissible.sort_values("_offset", ascending=False)

    if limit:
        admissible = admissible.head(limit)
    out = []
    for _, row in admissible.iterrows():
        offset = int(row["_offset"])
        store = row.get("_store_offset")
        clock.record(
            tool, str(row.get("category") or "note"), offset,
            "context" if offset <= clock.context_cutoff else "result",
            store_offset=None if store is None or pd.isna(store) else store,
        )
        out.append(
            {
                "category": _clean(row.get("category")),
                "description": _clean(row.get("description")),
                "offset": offset,
                "when": format_offset(offset),
                "text": str(row.get("text") or "").strip(),
                "saves": int(row.get("_saves") or 1),
            }
        )
    return {"available": True, "notes": out, "n_matched": len(out), "pending": pending}


def _admitted_notes(stay, clock: StayClock,
                    categories: Optional[Iterable[str]] = None) -> tuple[pd.DataFrame, list[dict]]:
    """Notes readable at the cutoff, and radiology studies whose report was not back yet.

    * A note with a ``charttime`` needs it and its ``storetime`` inside the window: the
      later of the two is when it reached the record.
    * A note with only a ``chartdate`` (ECG, echo) is admitted once that whole day lies
      before the cutoff.
    * A radiology note has no ``storetime`` at all and its ``charttime`` is the study, so
      the report is admitted at the study plus MIMIC-IV's turnaround
      (``mimic_availability.radiology_delay``: ~2 h for an emergency-department film,
      ~4 h in the unit). Until then the study is returned in ``pending`` - that it was
      done is known, what it showed is not. Before 2026-10-14 the report was served at
      the study time.
    """
    note = stay.note
    frame = note.copy()
    if "category" in frame.columns:
        trimmed = note_category(frame)
        frame = frame[~trimmed.isin(WITHHELD_NOTE_CATEGORIES)]
        if categories:
            wanted = {c.strip().casefold() for c in categories}
            frame = frame[note_category(frame).str.casefold().isin(wanted)]
    if "iserror" in frame.columns:
        frame = frame[pd.to_numeric(frame["iserror"], errors="coerce").fillna(0) == 0]

    timed = frame[frame["charttime"].notna()]
    admissible = clock.clip(timed, "charttime", scope="result", store_col="storetime")

    dated_only = frame[frame["charttime"].isna() & frame["chartdate"].notna()].copy()
    if not dated_only.empty:
        # End of the charted day must still be before the cutoff.
        end_of_day = pd.to_datetime(dated_only["chartdate"], errors="coerce") + pd.Timedelta(
            hours=23, minutes=59
        )
        dated_only["_offset"] = clock.offsets(end_of_day)
        dated_only["_store_offset"] = clock.offsets(dated_only.get("storetime"))
        lo, hi = clock.result_window
        dated_only = dated_only[dated_only["_offset"].between(lo, hi)]
        admissible = pd.concat([admissible, dated_only], ignore_index=True)

    pending: list[dict] = []
    if not admissible.empty and "category" in admissible.columns:
        radiology = (note_category(admissible) == "Radiology") & admissible["charttime"].notna()
        if radiology.any():
            ready_at = admissible["_offset"] + admissible["_offset"].map(availability.radiology_delay)
            waiting = radiology & (ready_at > clock.result_window[1])
            for _, row in admissible[waiting].sort_values("_offset", ascending=False).iterrows():
                pending.append({"description": _clean(row.get("description")),
                                "offset": int(row["_offset"]),
                                "when": format_offset(int(row["_offset"]))})
            admissible = admissible[~waiting]
    return admissible, pending


# --------------------------------------------------------------------------
# Procedures and lines
# --------------------------------------------------------------------------


def fetch_procedures_performed(stay, clock: StayClock) -> list[dict]:
    """Lines, tubes and bedside procedures already in place.

    MetaVision only: ``PROCEDUREEVENTS_MV`` does not exist for CareVue stays,
    which are 43% of the demo.  A CareVue stay therefore returns an empty list,
    and the renderer says which case it is rather than letting the agent read
    "no lines" out of "no table".
    """
    procedures = _drop_rewritten(getattr(stay, "procedure_mv", None))
    if procedures is None or procedures.empty:
        clock.record("Procedures", "procedures", None, "denied")
        return []
    # A line or a ventilation episode is a span, stored when it is closed: admitted from
    # its start, its end shown only once it has passed (StayClock.clip_spans). A chest
    # film or an ECG is a single entry and keeps the storetime rule.
    admissible = clock.clip_spans(procedures, "starttime", "endtime", store_col="storetime")
    if admissible.empty:
        clock.record("Procedures", "procedures", None, "denied")
        return []
    labelled = _labelled_chart(stay, admissible)
    out = []
    for _, row in labelled.sort_values("_offset").iterrows():
        offset = int(row["_offset"])
        clock.record("Procedures", str(row.get("label")), offset,
                     "context" if offset <= clock.context_cutoff else "result",
                     store_offset=None if row["_span"] else _store(row))
        out.append(
            {
                "procedure": _clean(row.get("label")),
                "location": _clean(row.get("location")),
                "offset": offset,
                "when": format_offset(offset),
                "in_place": bool(row["_running"]),
                # how long it has been in so far - its total duration lies after the cutoff
                "in_place_for": (format_span(clock.context_cutoff - _console_minute(row["_offset"]))
                                 if row["_running"] else None),
                "until": (format_offset(int(row["_end_offset"]))
                          if row["_span"] and not row["_running"] else None),
            }
        )
    return out


# --------------------------------------------------------------------------
# Chart overview
# --------------------------------------------------------------------------


def fetch_chart_overview(stay, clock: StayClock) -> dict:
    """What this particular chart holds, and what it structurally cannot.

    There are three reasons a domain can be empty, and they need different responses:

    * the patient genuinely has nothing recorded;
    * the *era* does not record it - CareVue has no ``PROCEDUREEVENTS_MV`` at
      all, so lines, ventilation events and dialysis events are structurally
      absent for 43% of the demo;
    * the *extract* does not carry it - the demo has no notes.

    Reporting the era and the extract-level gaps is what lets the agent read an
    absence correctly instead of inferring a negative finding from silence.
    """
    overview: dict[str, Any] = {
        "icustay_id": stay.icustay_id,
        "source_system": stay.dbsource,
        "care_unit": stay.care_unit,
        "boundary": clock.describe(),
        "domains": [],
        "structural_gaps": [],
        "laboratory_analytes_on_record": [],
    }

    def _count(frame: Optional[pd.DataFrame], time_col: str, store_col: str) -> int:
        if frame is None or frame.empty:
            return 0
        return int(len(clock.clip(frame, time_col, scope="result", store_col=store_col)))

    # Every count goes through the rule its tool reads by, so the inventory never
    # announces a result the tool would not show. Cultures count specimens, not rows:
    # a culture's rows are its organisms and sensitivities, so a row count would say
    # which cultures grew something before the tool may (2026-10-14).
    era = str(stay.dbsource).lower()
    notes_on = notes_available(stay)
    specimens = _specimen_rows(stay, clock)
    procedures = getattr(stay, "procedure_mv", None)
    # Named after the tool that reads each one, so the inventory and the palette
    # say the same words (2026-09-16). Since 2026-12-08 Labs also reads urine and microbiology and the notes
    # come with the nursing assessment: those counts stay apart and name the tool in brackets.
    counts = [
        ("Vitals", _count(stay.chart, "charttime", "storetime")),
        ("Labs", len(_lab_rows(stay, clock, exclude_fluid="Urine"))),
        ("Urine chemistry (in Labs)", len(_lab_rows(stay, clock, fluid="Urine"))),
        ("Microbiology (in Labs)", 0 if specimens.empty else
         int(specimens.groupby(["spec_type_desc", "_offset"]).ngroups)),
        ("Imaging", len(_admitted_notes(stay, clock, IMAGING_NOTE_CATEGORIES)[0]) if notes_on else 0),
        ("Notes (in Nursing assessment and notes)",
         (len(_admitted_notes(stay, clock, NARRATIVE_NOTE_CATEGORIES)[0]) if notes_on else 0)
         + len(_prior_summary_rows(stay, clock))),
        ("Current therapy", len(_given_rows(stay, clock))),
        ("Fluid balance", _count(stay.output, "charttime", "storetime")),
    ]
    if era != "carevue":
        counts.append(("Procedures", 0 if procedures is None or procedures.empty else len(
            clock.clip_spans(_drop_rewritten(procedures), "starttime", "endtime",
                             store_col="storetime"))))
    for name, n in counts:
        overview["domains"].append({"domain": name, "rows_in_window": int(n)})

    if str(stay.dbsource).lower() == "carevue":
        overview["structural_gaps"].append(
            "This stay is charted in CareVue. PROCEDUREEVENTS_MV does not exist "
            "for CareVue stays, so lines, intubation, extubation, dialysis and "
            "cardiac-arrest events are absent by construction - not by absence "
            "of the event. Ventilation must be read from ventilator settings in "
            "the flowsheet instead."
        )
    # A patient with no notes is not a structural gap - the inventory already
    # says "Nothing yet in: Notes". Only an extract that carries none is.
    if "note" in getattr(stay, "absent_tables", ()):
        overview["structural_gaps"].append(
            "NOTEEVENTS is absent from this extract, so no free-text note can be "
            "served for any patient here."
        )
    elif "note" in getattr(stay, "empty_tables", ()):
        overview["structural_gaps"].append(
            "This extract has no free-text notes. Radiology reports, ECG and "
            "echo reports and nursing narrative cannot be retrieved for any "
            "patient here."
        )

    # Which analytes actually exist for this patient.
    admissible = _lab_rows(stay, clock)
    if not admissible.empty:
        overview["laboratory_analytes_on_record"] = sorted(
            {
                f"{row['label']}"
                + (f" ({row['fluid']})" if _clean(row.get("fluid")) not in (None, "Blood") else "")
                for _, row in admissible.iterrows()
                if _clean(row.get("label"))
            }
        )

    coverage = items.concept_coverage(stay.chart) if stay.chart is not None else pd.DataFrame()
    overview["vital_concepts_resolved"] = (
        [] if coverage.empty else sorted(set(coverage["concept"].tolist()))
    )
    return overview


# --------------------------------------------------------------------------
# Static record
# --------------------------------------------------------------------------


#: A section of a MIMIC discharge letter runs to the next "Heading:" line.
_LETTER_SECTION_END = r"(?=\n[A-Z][A-Za-z /'&-]{3,60}:|\Z)"


def _letter_section(text: str, heading: str) -> str:
    found = re.search(rf"^{re.escape(heading)}:\s*(.*?){_LETTER_SECTION_END}", text,
                      flags=re.M | re.S)
    return " ".join(found.group(1).split()) if found else ""


def chief_complaint(stay) -> Optional[str]:
    """The reason for admission, from this admission's discharge letter.

    The letter is never served (``WITHHELD_NOTE_CATEGORIES``): it is written at
    discharge. Its Chief Complaint is the one exception - the reason the patient
    came in, known at admission by definition - because the physician console
    shows it at the top of every case (2026-09-24) and the two readers
    must start from the same facts. The history of present illness stays out:
    in about 1 in 15 test patients it already describes the ICU course.

    Same letter as the console's: of several versions of this admission's
    letter, the one with the longest hospital course.
    """
    if not notes_available(stay):
        return None
    note = stay.note
    if note is None or note.empty or "text" not in note.columns or "category" not in note.columns:
        return None
    letters = note[note_category(note) == "Discharge summary"]
    if "iserror" in letters.columns:
        letters = letters[pd.to_numeric(letters["iserror"], errors="coerce").fillna(0) == 0]
    texts = [t for t in letters["text"].dropna() if isinstance(t, str)]
    if not texts:
        return None
    best = max(texts, key=lambda t: len(_letter_section(t, "Brief Hospital Course")))
    reason = _letter_section(best, "Chief Complaint")
    return reason if reason and reason.lower() not in ("none", "none.") else None


def fetch_admission_context(stay, clock: StayClock) -> dict:
    """Demographics and the circumstances of the admission.

    Everything here is known at ICU admission by definition: who the patient
    is, where they came from, how long they were downstairs, what the referral
    said - the static rows with the outcome columns stripped.
    """
    return {
        "icustay_id": stay.icustay_id,
        "age": stay.age,
        "age_masked": stay.age_is_masked,
        "sex": stay.sex,
        "care_unit": stay.care_unit,
        "admission_type": _clean(stay.static.get("admission_type")),
        "admission_location": stay.admit_source,
        "referral_reason": stay.referral_reason,
        "chief_complaint": chief_complaint(stay),
        "ethnicity": _clean(stay.static.get("ethnicity")),
        "language": _clean(stay.static.get("language")),
        "marital_status": _clean(stay.static.get("marital_status")),
        "insurance": _clean(stay.static.get("insurance")),
        "pre_icu_minutes": stay.pre_icu_minutes,
        "ed_minutes": stay.ed_minutes,
        "source_system": stay.dbsource,
    }


# --------------------------------------------------------------------------
# Whole-domain reads (2026-09-16)
# --------------------------------------------------------------------------
#
# 2026-09-16: leave the *requesting* out - the physician and the agent
# should reach everything available at this moment. The time boundary already
# decides what may be seen, so making a reader name an analyte, a culture site
# or an imaging study put a guess in front of the data without protecting
# anything, and punished not knowing this extract's vocabulary. These functions
# return every row of a domain that the boundary admits. One access is still
# recorded per item, so the audit counts what was seen rather than how it was
# asked for.

#: Imaging reports live in NOTEEVENTS; everything else narrative is Notes.
IMAGING_NOTE_CATEGORIES = ("Radiology", "Echo")
NARRATIVE_NOTE_CATEGORIES = tuple(
    c for c in ADMISSIBLE_NOTE_CATEGORIES if c not in IMAGING_NOTE_CATEGORIES
)


def _result_row(row) -> dict:
    offset = int(row["_offset"])
    return {
        "value": _num(row.get("valuenum")),
        "text": _clean(row.get("value")),
        "unit": _clean(row.get("valueuom")),
        "flag": _clean(row.get("flag")),
        "offset": offset,
        "when": format_offset(offset),
        # Not rendered: when it came back, and from what (the audit reads these).
        "available": _num(row.get("_available_offset")),
        "basis": row.get("_result_basis"),
    }


def fetch_lab_panel(stay, clock: StayClock, tool: str = "Labs",
                    fluid: Optional[str] = None, exclude_fluid: Optional[str] = None,
                    max_points: Optional[int] = None) -> dict:
    """Every analyte resulted for this patient inside the window, with its trend.

    Replaces ordering an analyte at a time and the separate trend tool: each
    analyte carries its latest result and the ones before it, which is what
    "which way is the creatinine going" needed a second call for.
    """
    empty = {"analytes": [], "n_analytes": 0, "n_results": 0}
    # A result counts once it had come back: the draw plus the analyte's turnaround.
    admissible = _lab_rows(stay, clock, fluid=fluid, exclude_fluid=exclude_fluid)
    if admissible.empty:
        clock.record(tool, "laboratory", None, "denied")
        return empty

    sex = getattr(stay, "sex", None)
    analytes, n_results = [], 0
    for (label, fluid_name), block in admissible.sort_values("_offset").groupby(
        ["label", "fluid"], dropna=False
    ):
        rows = [_result_row(row) for _, row in block.iterrows()]
        n_results += len(rows)
        latest = rows[-1]
        # The laboratory's own range for this analyte, and which way this value
        # falls outside it - the two things a printed report always carries.
        reference = items.reference_range(str(label), _clean(fluid_name), sex)
        direction = None
        if reference is not None and latest.get("value") is not None:
            if latest["value"] < reference[0]:
                direction = "low"
            elif latest["value"] > reference[1]:
                direction = "high"
        clock.record(
            tool, str(label), latest["offset"],
            "context" if latest["offset"] <= clock.context_cutoff else "result",
        )
        analytes.append(
            {
                "analyte": str(label),
                "fluid": _clean(fluid_name),
                "latest": latest,
                # every earlier result with its draw time (since 2026-12-06; the last five until then)
                "history": rows[-max_points:-1] if max_points else rows[:-1],
                "n_results": len(rows),
                "reference": list(reference) if reference else None,
                "direction": direction,
            }
        )
    analytes.sort(key=lambda a: a["analyte"].casefold())
    return {
        "analytes": analytes,
        "n_analytes": len(analytes),
        "n_results": n_results,
        "timing_basis": f"times are draws; {availability.describe()}",
    }


def fetch_labs(stay, clock: StayClock) -> dict:
    """Blood and serum laboratory: everything resulted by this moment."""
    return fetch_lab_panel(stay, clock, tool="Labs", exclude_fluid="Urine")


def fetch_urine_chemistry(stay, clock: StayClock) -> dict:
    """Urine chemistry and microscopy: everything resulted by this moment."""
    return fetch_lab_panel(stay, clock, tool="UrineChemistry", fluid="Urine")


def fetch_microbiology_all(stay, clock: StayClock) -> dict:
    """Every specimen sent inside the window, as far as the laboratory had reported it.

    A culture is not one result, and MIMIC-III stores only when the specimen was taken.
    Until 2026-10-14 the organism and its sensitivities were served from that moment -
    an *E. coli* with twelve sensitivities beside a blood culture drawn ten minutes
    earlier. Now each specimen is staged on MIMIC-IV's turnaround for its kind
    (``mimic_availability.culture_stage``): pending; for a positive blood culture
    "positive, organism to follow"; the organism; its sensitivities. A negative culture
    reads "no growth" only from its final report, and a positive one is "pending" until
    its first stage, so the two cannot be told apart earlier - as on the ward.

    A specimen whose rows carry no organism is a real negative culture, not a
    documentation gap.
    """
    empty = {"specimens": [], "n_specimens": 0}
    admissible = _specimen_rows(stay, clock)
    if admissible.empty:
        clock.record("Microbiology", "microbiology", None, "denied")
        return empty

    reading = clock.result_window[1]
    specimens = []
    sites = admissible["spec_type_desc"].astype(str)
    offsets = admissible["_offset"].astype(int)
    for (site, offset), block in admissible.groupby([sites, offsets]):
        positive = bool(block["org_name"].notna().any())
        stage = availability.culture_stage(site, positive, offset, reading)
        clock.record(
            "Microbiology", f"{site} ({stage})", int(offset),
            "context" if int(offset) <= clock.context_cutoff else "result",
        )
        organisms = []
        if stage in ("organism", "sensitivities"):
            for organism, rows in block[block["org_name"].notna()].groupby("org_name"):
                sensitivities = [
                    {
                        "antibiotic": _clean(r.get("ab_name")),
                        "interpretation": _clean(r.get("interpretation")),
                    }
                    for _, r in rows.iterrows()
                    if _clean(r.get("ab_name"))
                ] if stage == "sensitivities" else []
                organisms.append({"organism": str(organism), "sensitivities": sensitivities})   # all (12 until 2026-12-07)
        specimens.append(
            {
                "site": str(site),
                "taken_offset": int(offset),
                "taken_when": format_offset(int(offset)),
                "stage": stage,
                "organisms": organisms,
                "no_growth": stage == "no_growth",
            }
        )
    specimens.sort(key=lambda s: s["taken_offset"])
    return {
        "specimens": specimens,
        "n_specimens": len(specimens),
        "timing_basis": f"times are specimens; {availability.describe()}",
    }


def _imaging_events_all(stay, clock: StayClock) -> list[dict]:
    """Imaging studies MetaVision recorded as performed, whatever the modality."""
    procedures = getattr(stay, "procedure_mv", None)
    if procedures is None or procedures.empty:
        return []
    wanted: set[int] = set()
    for name, ids in items.PROCEDURE_ITEMIDS.items():
        if any(token in name.casefold() for token in ("x-ray", "ct", "ultrasound", "echo")):
            wanted.update(ids)
    slice_ = procedures[procedures["itemid"].astype("Int64").isin(wanted)]
    admissible = clock.clip(slice_, "starttime", scope="result", store_col="storetime")
    if admissible.empty:
        return []
    labelled = _labelled_chart(stay, admissible)
    out = []
    for _, row in labelled.sort_values("_offset").iterrows():
        offset = int(row["_offset"])
        clock.record("Imaging", str(row.get("label")), offset, "result")
        out.append({"study": _clean(row.get("label")), "when": format_offset(offset)})
    return out


def fetch_imaging(stay, clock: StayClock, limit: Optional[int] = None) -> dict:
    """Every imaging report inside the window, plus studies recorded as performed.

    A study recorded as performed with no report says what the team was worried
    about, and is returned even where the extract carries no reports at all.
    """
    performed = _imaging_events_all(stay, clock)
    reports = fetch_notes(
        stay, clock, categories=IMAGING_NOTE_CATEGORIES, query=None, limit=limit, tool="Imaging"
    )
    return {
        "available": bool(reports.get("available")),
        "reports": reports.get("notes") or [],
        "pending": reports.get("pending") or [],
        "performed": performed,
        "reason": reports.get("reason"),
    }


def fetch_free_text(stay, clock: StayClock, contains: Optional[str] = None,
                    limit: Optional[int] = None) -> dict:
    """Physician, nursing and other narrative inside the window, then the discharge summaries of earlier admissions.

    Imaging and echo reports are left to :func:`fetch_imaging` so the two tools
    do not return the same report twice. The earlier summaries (:func:`fetch_prior_summaries`, since 2026-12-07)
    come after this admission's notes: they are older than all of them, so the list stays newest first. ``limit``
    applies to this admission's notes.
    """
    out = fetch_notes(
        stay, clock, categories=NARRATIVE_NOTE_CATEGORIES, query=contains, limit=limit,
        tool="Notes",
    )
    if not out.get("available"):
        return out
    prior = fetch_prior_summaries(stay, clock, contains, tool="Notes")
    if prior:
        out = {**out, "notes": list(out.get("notes") or []) + prior,
               "n_matched": int(out.get("n_matched") or 0) + len(prior)}
    return out


def _prior_summary_rows(stay, clock: StayClock) -> pd.DataFrame:
    """The earlier-admission discharge summaries the agent may read at the cutoff (``MimicStay.prior_summaries``).

    2026-12-07: the agent gets them only where they belong safely to an earlier admission. The stay loader
    selects them as the Oracle does (another admission of the patient, discharged before this ICU admission, the two
    latest summaries); a row is then kept only if

    * its own date lies before the day this hospital admission began, so it was written before this admission, and
      that earlier admission also began before this one;
    * the end of that date, the time it counts from (a summary carries a date, no time), lies before the cutoff.

    MIMIC-III shifts all dates of one patient by the same amount, so the order of a patient's admissions survives
    de-identification, and a note carries ``hadm_id`` (never ``icustay_id``), so a summary belongs to an admission.
    Checked 2026-12-07 on the 422 summaries the Oracle reads in the official runs: every one dated before the current
    admission, its header's admission and discharge dates those of the linked admission in 97-100 %, none pointing to
    the current or a later admission. Adds ``_offset`` (end of the date) and ``_days_before`` (from the earlier
    admission's discharge to this ICU admission).
    """
    prior = getattr(stay, "prior_summaries", None)
    if prior is None or prior.empty:
        return pd.DataFrame()
    frame = prior[note_category(prior) == "Discharge summary"]
    if "iserror" in frame.columns:
        frame = frame[pd.to_numeric(frame["iserror"], errors="coerce").fillna(0) == 0]
    if frame.empty:
        return pd.DataFrame()
    dated = pd.to_datetime(frame["chartdate"], errors="coerce").dt.normalize()
    current = pd.to_datetime(frame["current_admittime"], errors="coerce").dt.normalize()
    discharged = pd.to_datetime(frame["prior_dischtime"], errors="coerce")
    began = pd.to_datetime(frame["prior_admittime"], errors="coerce")
    safe = (dated.notna() & current.notna() & (dated < current)
            & (began < pd.to_datetime(frame["current_admittime"], errors="coerce"))
            & (discharged < pd.Timestamp(stay.intime)))
    frame = frame[safe].copy()
    if frame.empty:
        return frame
    frame["_offset"] = clock.offsets(dated[safe] + pd.Timedelta(hours=23, minutes=59))
    frame = frame[frame["_offset"] <= clock.context_cutoff]
    frame["_days_before"] = (pd.Timestamp(stay.intime) - discharged[frame.index]).dt.total_seconds() / 86400
    return frame


def fetch_prior_summaries(stay, clock: StayClock, query: Optional[str] = None, tool: str = "Notes") -> list[dict]:
    """The discharge summaries of earlier admissions (:func:`_prior_summary_rows`), newest first, in full.

    With ``query``, those containing one of its words, the plain-text match of :func:`fetch_notes`. Each is recorded
    on the clock as context at the end of its date, which lies before this admission: never a violation.
    """
    frame = _prior_summary_rows(stay, clock)
    if frame.empty:
        return []
    if query:
        terms = [t for t in str(query).casefold().split() if len(t) > 2]
        if terms:
            text = frame["text"].astype(str).str.casefold()
            frame = frame[sum(text.str.count(term) for term in terms) > 0]
    out = []
    for _, row in frame.sort_values(["_offset", "row_id"], ascending=False).iterrows():
        offset = int(row["_offset"])
        clock.record(tool, "Discharge summary (earlier admission)", offset, "context")
        days = float(row["_days_before"])
        out.append(
            {
                "category": "Discharge summary",
                "description": _clean(row.get("description")),
                "offset": offset,
                "when": (f"that admission ended {int(days * 24)} h before this ICU admission" if days < 2 else
                         f"that admission ended {int(days)} days before this ICU admission"),
                "text": str(row.get("text") or "").strip(),
                "saves": 1,
                "prior_admission": True,
                "source": f"NOTEEVENTS:{int(row['row_id'])}",     # for the leakage audit; never printed
            }
        )
    return out


def fetch_background(stay, clock: StayClock) -> dict:
    """Who this patient is, how they got here, and what they were already on.

    AdmissionContext and PastHistory were one question asked twice: the history
    MIMIC-III can give is the hospital service and this admission's
    medication orders, and the service was already in the admission context.
    """
    return {
        "context": fetch_admission_context(stay, clock),
        "history": fetch_past_history(stay, clock, tool="Background"),
        "admission_form": fetch_admission_form(stay, clock),
    }

