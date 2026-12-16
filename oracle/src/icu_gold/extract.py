"""Build full-stay teacher payloads from the credentialed MIMIC-III release.

Reads the parquet mirror through DuckDB.  ``make_dataset``-style pandas loads of
``CHARTEVENTS`` do not fit in this machine's memory; the columnar mirror plus a
pushed-down predicate reads one stay in under a second.

Two traps this module exists to avoid
-------------------------------------
``NOTEEVENTS.category`` is stored right-padded for three of its fifteen values:
``'Physician '``, ``'Respiratory '`` and ``'Case Management '``.  Every category
comparison here goes through ``trim()``.  A filter written against
``'Physician'`` matches nothing and returns a clean, silent, empty result - and
physician notes are the longest and most diagnostic category in the database.

Availability is not one rule.  ``LABEVENTS`` has no ``storetime`` column at all,
radiology reports have the column but it is null in all 522,279 rows, and ECG,
echo and discharge summaries carry no ``charttime`` either.  A single
``max(charttime, storetime)`` would quietly assume a release time for half the
record.  :data:`NOTE_AVAILABILITY` states the policy per category and the
payload carries it, so a downstream sensitivity analysis can change it.
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.util
import math
import sys
from collections import Counter
from pathlib import Path

import duckdb
import pandas as pd

from .contract import VERSION, VERSION_V3, VERSION_V4, digest, format_prompt, is_available, write_json
from . import monitor_data, monitor_view

ROOT = Path(__file__).resolve().parents[2]
WORKSPACE = ROOT.parent
PARQUET = Path.home() / "!Developing_Code/Datasets/mimic-iii_parquet"
PORT = WORKSPACE / "agent"
#: The waveform/monitor builders and their work dirs (agent/ews_waveform until 2026-11-25).
FEATURES = WORKSPACE / "lightgbm_deterioration_model" / "features"
ONSETS = FEATURES / "cohort/panel_onsets.parquet"
SPLITS = PORT / "src/raw/cohort/splits.csv"
#: Per-window monitor coverage, built by lightgbm_deterioration_model/features/scripts/build_monitor_coverage.py,
#: one table per work dir: work_full holds the 5,919 stays of the FIDDLE-rooted cohort,
#: work_add the 533 stays added when FIDDLE was dropped (2026-09-25). No stay is in both.
MONITOR_WINDOWS_PARTS = tuple(FEATURES / f"{d}/monitor_windows.parquet"
                              for d in ("work_full", "work_add"))
MONITOR_WINDOWS = MONITOR_WINDOWS_PARTS[0]      # kept for callers that name the old table


def monitor_windows(columns=None):
    """The coverage tables of every work dir that has one, as one frame."""
    parts = [pd.read_parquet(p, columns=columns) for p in MONITOR_WINDOWS_PARTS if p.exists()]
    frame = pd.concat(parts, ignore_index=True)
    assert not frame.duplicated(["icustay_id", "end_min"]).any(), "a stay in two work dirs"
    return frame

#: How a note's availability time is derived, keyed by trimmed category.
#: ``storetime`` - the column is populated; use it.
#: ``charttime_proxy`` - the column exists but is null for every row in the
#: table, so the charted time is the only candidate.  Declared, not assumed.
#: ``unknown`` - no minute-resolution time at all; hindsight only.
NOTE_AVAILABILITY = {
    "Nursing": "storetime", "Nursing/other": "storetime", "Physician": "storetime",
    "Respiratory": "storetime", "Nutrition": "storetime", "General": "storetime",
    "Rehab Services": "storetime", "Social Work": "storetime",
    "Case Management": "storetime", "Pharmacy": "storetime", "Consult": "storetime",
    "Radiology": "charttime_proxy",
    "ECG": "unknown", "Echo": "unknown", "Discharge summary": "unknown",
}
#: Written once the outcome is known.  Kept, because hindsight is the point of a
#: teacher pass, but flagged so it can never be mistaken for online context.
HINDSIGHT_ONLY_CATEGORIES = ("Discharge summary",)

#: ``mimic_items`` maps the canonical physiological concepts and nothing else,
#: so roughly three quarters of a MetaVision stay's chart rows fall outside it.
#: Most of that is genuinely noise - side rails, bed baths, alarm limits - but
#: not all: itemids 225309/225310/225312 ("ART BP ...") are a *second* invasive
#: arterial pressure family that the map does not carry, and 276 stays chart
#: invasive pressure only under it. A teacher pass that cannot see the arterial
#: line is not a teacher.
#:
#: Rather than editing the canonical map - which would silently change the
#: features the EWS arm is already trained on - substantive unmapped items are
#: added as a clearly separated supplement, selected by ``D_ITEMS.category`` and
#: carried in their SOURCE units with no conversion.
SUPPLEMENT_CATEGORIES = (
    "Routine Vital Signs",  # where ART BP actually lives, not Hemodynamics
    "Hemodynamics", "Cardiovascular", "Cardiovascular (Pacer Data)",
    "Cardiovascular (Pulses)", "IABP", "Impella", "Neurological",
    "Pain/Sedation", "Pulmonary", "Respiratory", "GI/GU", "General",
    "Adm History/FHPA",
)
#: Excluded on purpose: ``Labs`` duplicates LABEVENTS, ``Treatments`` is
#: positioning and hygiene, and ``Alarms``, ``ADT``, ``Access Lines - *``,
#: ``Restraint/Support Systems``, ``Skin - *`` and ``Output`` carry no direction
#: signal. ``D_ITEMS.category`` is NULL for 210 million of the 211 million
#: CareVue rows, so this supplement is MetaVision-only by construction.

#: RealICU's own window parameters, taken from the released code rather than
#: from the paper. ``config/config.json`` sets
#: ``agent_time_windows.current_window_hours = 0.5`` and
#: ``create_memory.py`` defaults the step to the same value, so the generation
#: grid is **contiguous** 30-minute windows - the docstring example in
#: ``data_parser.create_time_windows`` spells it out:
#: ``window 0 current=[0h,0.5h], window 1 current=[0.5h,1h], ...``.
#:
#: The paper describes 30-minute windows sampled every two hours and separately
#: action-density sampling for physician annotation. The released parser allows
#: a contiguous grid; the Oracle generation runner is not released. Our review
#: stride plus endpoint neighbours is a LOCAL sampling choice, not a verified
#: reproduction of their physician sampling. See CLINICIAN_REVIEW_FINDINGS.md.
#:
#: Their parser also stops emitting windows at the first outcome-revealing
#: event - discharge summary, death, hospital leave. Our adapter instead stops
#: at death or ICU discharge; it does not reproduce every upstream stop event.
REALICU = {
    "current_window_hours": 0.5,
    "window_step_hours": 0.5,
    "pre_icu_history_hours": 48.0,      # config.json; the function default is 72
    "num_discharge_summaries": 2,       # prior-admission reports used as history
    "include_pre_icu_data": True,
}
REVIEW_STRIDE_H = 2.0

LAB_LOOKBACK_MIN = int(REALICU["pre_icu_history_hours"] * 60)


def load_concepts():
    """Reuse the port's CareVue/MetaVision map rather than mining a second one."""
    path = PORT / "src/mimic_items.py"
    # mimic_items imports mimic_lab_reference as a top-level module.
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location("icu_gold_mimic_items", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module, hashlib.sha256(path.read_bytes()).hexdigest()


_AVAILABILITY = None


def load_availability():
    """The agent's own module for when a result reached the record (agent)."""
    global _AVAILABILITY
    if _AVAILABILITY is None:
        path = PORT / "src/mimic_availability.py"
        spec = importlib.util.spec_from_file_location("icu_gold_mimic_availability", path)
        _AVAILABILITY = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_AVAILABILITY)
    return _AVAILABILITY


#: Written into every payload since 2026-10-16, so a reader knows its lab times are
#: already on the ICU chart's clock (the console then does not shift them again).
LAB_CLOCK = ("LABEVENTS moved onto the ICU chart's clock: +60 min for admissions whose labs run "
             "an hour behind their MetaVision copies (MIT-LCP/mimic-code #784)")


def connect():
    con = duckdb.connect()
    for name in ("PATIENTS", "ADMISSIONS", "ICUSTAYS", "CHARTEVENTS", "LABEVENTS",
                 "OUTPUTEVENTS", "INPUTEVENTS_MV", "INPUTEVENTS_CV",
                 "PROCEDUREEVENTS_MV", "MICROBIOLOGYEVENTS", "D_ITEMS", "D_LABITEMS"):
        con.execute(f"CREATE VIEW {name} AS SELECT * FROM '{PARQUET / (name + '.parquet')}'")
    con.execute(f"CREATE VIEW NOTEEVENTS AS SELECT * EXCLUDE (category), "
                f"trim(category) AS category FROM '{PARQUET / 'NOTEEVENTS.parquet'}'")
    con.execute(f"CREATE VIEW onsets AS SELECT * FROM '{ONSETS}'")
    con.register("monitor_spans", monitored_spans())
    return con


# ---------------------------------------------------------------------------
# Cohort
# ---------------------------------------------------------------------------

#: Declared strata for the engineering pilot.  This is deliberately enriched:
#: three arbitrary stays would almost all be uneventful and would exercise
#: neither the deteriorating label nor the change=new path.  It is therefore a
#: pipeline test, and carries no prevalence, alarm-burden or accuracy meaning.
STRATA = {
    "A_death": ("deteriorates to death in the ICU",
                "o.death_h IS NOT NULL AND o.death_h <= o.los_h"),
    "B_vaso": ("mid-stay vasopressor/inotrope start after a clean baseline, survives",
               "o.death_h IS NULL AND a.hospital_expire_flag = 0"
               " AND o.vaso_h BETWEEN 4 AND o.los_h - 4"
               " AND (o.vent_h IS NULL OR o.vent_h >= 4)"
               " AND (o.sepsis_h IS NULL OR o.sepsis_h >= 4)"),
    "C_quiet": ("no panel onset, survives",
                "o.death_h IS NULL AND o.vaso_h IS NULL AND o.vent_h IS NULL"
                " AND o.sepsis_h IS NULL AND o.aki_h IS NULL"
                " AND a.hospital_expire_flag = 0"),
}

#: The note requirement is RealICU's: the stay needs a discharge summary
#: (2026-09-18). It replaced ">= 3 nursing and >= 2 physician notes in the stay, 15k-90k
#: characters", which in the waveform cohort was really a unit filter: nursing and
#: physician notes exist for 2% of MICU, 2% of CSRU and 0.3% of TSICU stays there (vs
#: ~40% across MetaVision), so the old pool was 162 patients, almost all SICU and CCU.
#: MIMIC-IV-Note, RealICU's source, has no nursing or physician notes at all.
#: One deliberate difference from RealICU's selector: no 7-day window between ICU
#: discharge and the summary. Theirs ties a summary to the right ICU stay when a
#: hospital stay holds several; the single-ICU-stay clause below already does that here,
#: and the window would only drop 151 patients with a long ward stay afterwards.
STAY_FILTER = """
  o.split = 'train'
  AND o.los_h BETWEEN 20 AND 60
  AND o.hadm_id IN (SELECT hadm_id FROM ICUSTAYS GROUP BY 1 HAVING count(*) = 1)
  AND datediff('day', p.dob, s.intime) / 365.2425 BETWEEN 18 AND 89
  AND nc.discharge_summaries >= 1
"""

#: The Oracle labels only what the student can watch. A 30-minute window is
#: monitored when at least MONITOR_MIN_MINUTES of its minutes carry any of the 11
#: monitor channels; coverage is bimodal (82% of windows 30/30, 15% 0/30), so the
#: cut barely matters. Only the longest contiguous run of monitored windows is
#: annotated, and a stay is eligible only when that run reaches
#: MONITOR_MIN_SPAN_H - the same 20 h floor the LOS filter sets for a stay.
#:
#: Why (Oracle_Domain_LightGBM.ipynb, 2026-09-18): students trained on the dense
#: pilot learned "monitor offline -> deteriorating" from windows labelled while the
#: monitor was off, and 104 of p02's 116 annotated windows had no monitor data. A
#: gap is never bridged: a bridged window is exactly the unmonitored label that
#: taught the shortcut.
MONITOR_MIN_MINUTES = 15
MONITOR_MIN_SPAN_H = 20
MONITOR_FILTER = (f"o.icustay_id IN (SELECT icustay_id FROM monitor_spans "
                  f"WHERE span_h >= {MONITOR_MIN_SPAN_H})")
BASE_FILTER = f"{STAY_FILTER}  AND {MONITOR_FILTER}\n"


def longest_monitored_run(end_min, monitored_min, measurable,
                          min_minutes=MONITOR_MIN_MINUTES):
    """(start_min, end_min) of the longest contiguous monitored run, or None.

    ``end_min`` are the ends of one stay's contiguous 30-minute windows. A window
    past the reach of the coverage table (``measurable`` false) has unknown
    coverage and never counts as monitored. The earliest run wins a tie.
    """
    end_min = list(end_min)
    assert all(b - a == 30 for a, b in zip(end_min, end_min[1:])), "contiguous windows"
    best, run = (0, None), 0
    for i, (minutes, known) in enumerate(zip(monitored_min, measurable)):
        run = run + 1 if (known and minutes >= min_minutes) else 0
        if run > best[0]:
            best = (run, i)
    if not best[0]:
        return None
    n, last = best
    return int(end_min[last]) - 30 * n, int(end_min[last])


def monitored_spans(path=None):
    """One row per stay: the span the Oracle may label, and its length in hours."""
    frame = (pd.read_parquet(path) if path else monitor_windows()).sort_values(["icustay_id", "end_min"])
    rows = []
    for stay, g in frame.groupby("icustay_id", sort=False):
        span = longest_monitored_run(g.end_min, g.monitored_min, g.measurable)
        if span is not None:
            rows.append((int(stay), *span, (span[1] - span[0]) / 60))
    return pd.DataFrame(rows, columns=["icustay_id", "span_start_min", "span_end_min", "span_h"])


def in_span(window, stay):
    return stay["span_start_min"] <= window["start_min"] and window["end_min"] <= stay["span_end_min"]


def _note_counts(con):
    con.execute("""CREATE OR REPLACE VIEW nc AS
        SELECT s.icustay_id,
          count(*) FILTER (WHERE n.category = 'Nursing'
                       AND n.charttime BETWEEN s.intime AND s.outtime) AS nursing,
          count(*) FILTER (WHERE n.category = 'Physician'
                       AND n.charttime BETWEEN s.intime AND s.outtime) AS physician,
          count(*) FILTER (WHERE n.category = 'Radiology'
                       AND n.charttime BETWEEN s.intime AND s.outtime) AS radiology,
          count(*) FILTER (WHERE n.category = 'Discharge summary') AS discharge_summaries,
          coalesce(sum(length(n.text))
                   FILTER (WHERE n.charttime BETWEEN s.intime AND s.outtime), 0)
            AS instay_note_chars
        FROM ICUSTAYS s
        LEFT JOIN NOTEEVENTS n ON n.hadm_id = s.hadm_id
             AND (n.iserror IS NULL OR n.iserror <> 1)
        GROUP BY 1""")


_COHORT_COLUMNS = """
    o.icustay_id, o.subject_id, o.hadm_id, o.los_h, o.death_h,
    o.vent_h, o.vaso_h, o.sepsis_h, o.aki_h, s.intime, s.outtime,
    s.dbsource, s.first_careunit, p.gender,
    datediff('day', p.dob, s.intime) / 365.2425 AS age,
    a.hospital_expire_flag, a.admittime, a.diagnosis,
    nc.nursing, nc.physician, nc.radiology, nc.discharge_summaries, nc.instay_note_chars,
    ms.span_start_min, ms.span_end_min, ms.span_h"""
_COHORT_FROM = """
    FROM onsets o
    JOIN ICUSTAYS s USING (icustay_id)
    JOIN ADMISSIONS a ON a.hadm_id = o.hadm_id
    JOIN PATIENTS p ON p.subject_id = o.subject_id
    JOIN nc ON nc.icustay_id = o.icustay_id
    LEFT JOIN monitor_spans ms ON ms.icustay_id = o.icustay_id"""


def eligible_pool(con, monitor_rule=True):
    """Every stay the Oracle may label, with a flag per declared stratum.

    ``monitor_rule=False`` returns the pool before the coverage requirement, for
    reporting what the requirement costs; nothing selects from it.
    """
    _note_counts(con)
    flags = ", ".join(f"coalesce(({p}), false) AS in_{k}" for k, (_, p) in STRATA.items())
    where = BASE_FILTER if monitor_rule else STAY_FILTER
    return con.execute(f"SELECT {flags}, {_COHORT_COLUMNS} {_COHORT_FROM} "
                       f"WHERE {where} ORDER BY o.subject_id").df()


def select_cohort(con):
    """One stay per stratum, first by subject_id. No tie-break on anything else.

    A stratum the base filter leaves empty is skipped with a warning rather than
    failing the build; ``build`` records it in the manifest.
    """
    _note_counts(con)
    rows = []
    for stratum, (description, predicate) in STRATA.items():
        frame = con.execute(f"""SELECT {_COHORT_COLUMNS} {_COHORT_FROM}
            WHERE {BASE_FILTER} AND {predicate}
            ORDER BY o.subject_id
            LIMIT 1""").df()
        if frame.empty:
            print(f"WARNING: no eligible stay for stratum {stratum} under the base filter "
                  f"(monitored span >= {MONITOR_MIN_SPAN_H} h); skipped", file=sys.stderr)
            continue
        row = frame.iloc[0].to_dict()
        row["stratum"], row["stratum_description"] = stratum, description
        rows.append(row)
    if not rows:
        raise ValueError("no eligible stay in any stratum")
    return rows


#: Strata of the scaled, sampled draw. Enriched on purpose - an unenriched draw is
#: mostly quiet stays and teaches "stable" - with the inclusion probability kept on
#: every row so the enrichment can be undone when estimating prevalence.
SAMPLE_STRATA = {
    "E_onset": "a documented panel onset (ventilation, vasopressor/inotrope, Sepsis-3 "
               "or death) inside the labelled span",
    "N_other": "no documented panel onset inside the labelled span",
}


def draw_sample(pool, n, seed, exclude_subjects=()):
    """Seeded draw of ``n`` eligible stays: half ``E_onset``, half ``N_other``.

    One stay per patient (the lowest icustay_id, fixed before the draw) and no
    patient who is already annotated, so the draw never puts one patient's stays
    on both sides of a patient-level split. Deterministic for a given pool and seed.
    """
    import numpy as np
    onset = pool[["vent_h", "vaso_h", "sepsis_h", "death_h"]].min(axis=1) * 60
    inside = onset.ge(pool.span_start_min) & onset.lt(pool.span_end_min)
    frame = pool.assign(stratum=np.where(inside, "E_onset", "N_other"))
    frame = frame[~frame.subject_id.isin(set(exclude_subjects))]
    frame = frame.sort_values(["subject_id", "icustay_id"]).drop_duplicates("subject_id")
    rng = np.random.default_rng(seed)
    picked = []
    for stratum, k in (("E_onset", n - n // 2), ("N_other", n // 2)):
        group = frame[frame.stratum == stratum].sort_values("icustay_id")
        k = min(k, len(group))
        rows = group.iloc[np.sort(rng.choice(len(group), size=k, replace=False))]
        picked.append(rows.assign(stratum_description=SAMPLE_STRATA[stratum],
                                  stratum_size=len(group),
                                  inclusion_probability=k / len(group) if len(group) else None))
    return pd.concat(picked, ignore_index=True)


#: RealICU's own Gold selection (paper S3.1/S3.3), adopted 2026-09-22 in place
#: of our event-anchored review subsample: candidates every 2 h, ~10 windows per stay,
#: 80% "busy" by action density and 20% as a control set.
#:
#: Their selection code was never released and "the fraction of action events inside
#: each window" is ambiguous. Two literal readings were tried on this data and both
#: select almost nothing: actions / the stay's busiest window >= 0.5 leaves 2-4 windows
#: per stay, and actions / all events in the window is smaller still, because a MIMIC-III
#: half hour holds dozens of chart rows per action. So the rule here is:
#:
#:   **busy = the window holds at least one action**, and the 80% are the busiest such
#:   windows (ties broken by the seeded draw); the 20% control set comes from the
#:   windows with no action at all. Where a stay has too few of either, the other
#:   bucket fills the gap.
#:
#: rho (actions / the stay's busiest window) is kept on every candidate window so the
#: selection can be re-derived or re-thresholded later.
#:
#: Known and accepted: measured on our dense stays, the density rule picks no window
#: holding a documented onset (vasopressor, intubation, Sepsis-3, death). It matches the
#: paper; it does not match where a clinician would look. Say so in the write-up.
GOLD = {
    "candidate_stride_h": 2.0,      # S3.1: 30-min windows at a 2-hour stride
    "candidates": "monitored windows only (>= 15 of 30 min) from the v6 split rounds on",
    "windows_per_stay": 10,         # S3.3: "approximately 10 windows per ICU stay"
    "busy_share": 0.8,              # S3.3: 80% busy, 20% control
    "busy_rule": "the window holds at least one action event",
    "rho": "actions in the window / max actions in any candidate window of the stay "
           "(recorded, not thresholded - see the module comment)",
    "action_sources": ["INPUTEVENTS", "PROCEDUREEVENTS"],
}
#: RealICU's ACTIONABLE_EVENT_CODES are drug start, drug prescription, procedure, body
#: input and transfer. PRESCRIPTIONS and TRANSFERS are not in this payload, so an action
#: here is an infusion/injection (INPUTEVENTS) or a procedure (PROCEDUREEVENTS).
ACTION_SOURCES = tuple(GOLD["action_sources"])


def action_density(grid, events):
    """rho per candidate window, and the action count it came from."""
    counts = []
    for window in grid:
        counts.append(sum(1 for e in events
                          if str(e.get("src", "")).split(":")[0] in ACTION_SOURCES
                          and e["t"] is not None
                          and window["start_min"] <= e["t"] < window["end_min"]))
    busiest = max(counts) if counts else 0
    return [(c / busiest if busiest else 0.0) for c in counts], counts


_MONITORED = None


def monitored_window_ends(icustay_id) -> set:
    """End minutes of the stay's 30-min windows with >= MONITOR_MIN_MINUTES of monitor."""
    global _MONITORED
    if _MONITORED is None:
        frame = monitor_windows(columns=["icustay_id", "end_min", "monitored_min"])
        frame = frame[frame.monitored_min >= MONITOR_MIN_MINUTES]
        _MONITORED = frame.groupby("icustay_id").end_min.apply(lambda x: set(x.astype(int)))
    return _MONITORED.get(int(icustay_id), set())


def gold_windows(grid, events, seed, stay_key=0, monitored_only=False):
    """RealICU's ~10 windows per stay: 2 h stride, then action density 80/20.

    Deterministic for a (seed, stay) pair. Windows keep their rho and action count so
    the selection can be audited, and the 20% control set is marked.
    """
    import numpy as np

    stride = int(GOLD["candidate_stride_h"] * 60)
    candidates = [w for w in grid if w["start_min"] % stride == 0]
    # The one declared deviation from RealICU (2026-09-23): only windows the bedside monitor
    # covers are candidates, so every label also serves the monitor-reading student.
    if monitored_only:
        covered = monitored_window_ends(stay_key)
        candidates = [w for w in candidates if w["end_min"] in covered]
    if not candidates:
        return []
    rho, counts = action_density(candidates, events)
    for window, r, c in zip(candidates, rho, counts):
        window["action_density"] = round(float(r), 3)
        window["action_events"] = int(c)
    rng = np.random.default_rng([seed, int(stay_key)])
    shuffled = [candidates[i] for i in rng.permutation(len(candidates))]
    busy = sorted([w for w in shuffled if w["action_events"] > 0],
                  key=lambda w: -w["action_events"])          # ties keep the shuffle
    quiet = [w for w in shuffled if w["action_events"] == 0]
    want = min(GOLD["windows_per_stay"], len(candidates))
    n_busy = min(len(busy), round(want * GOLD["busy_share"]))
    n_quiet = min(len(quiet), want - n_busy)
    n_busy = min(len(busy), want - n_quiet)                   # fill from the other bucket
    picked = busy[:n_busy] + quiet[:n_quiet]
    for window in picked:
        window["in_review_subsample"] = True
        window["density_bucket"] = "busy" if window["action_events"] else "control"
    return sorted(picked, key=lambda w: w["end_min"])


#: The cohort for the RealICU-sampled rounds: no monitor-coverage requirement (the
#: Oracle reads the chart, not the monitor), RealICU's own stay rules - one stay per
#: patient, ICU stays under 4 h dropped, balanced by ICU outcome and by length of stay
#: above/below 96 h. The 120 h ceiling is ours: beyond it the full-stay prompt stops
#: fitting the request budget.
GOLD_STAY_FILTER = """
  o.split = 'train'
  AND o.los_h BETWEEN 4 AND 120
  AND o.hadm_id IN (SELECT hadm_id FROM ICUSTAYS GROUP BY 1 HAVING count(*) = 1)
  AND datediff('day', p.dob, s.intime) / 365.2425 BETWEEN 18 AND 89
  AND nc.discharge_summaries >= 1
"""
GOLD_STRATA = {
    "D_short": "died in the ICU, stay under 96 h",
    "D_long": "died in the ICU, stay 96 h or longer",
    "S_short": "survived the ICU, stay under 96 h",
    "S_long": "survived the ICU, stay 96 h or longer",
}


def gold_pool(con):
    _note_counts(con)
    return con.execute(f"SELECT {_COHORT_COLUMNS} {_COHORT_FROM} "
                       f"WHERE {GOLD_STAY_FILTER} ORDER BY o.subject_id").df()


def stay_rows(con, icustay_ids):
    """Cohort rows for named stays, in any split - for the frozen split manifests."""
    _note_counts(con)
    ids = ",".join(str(int(i)) for i in icustay_ids)
    return con.execute(f"SELECT o.split AS split, {_COHORT_COLUMNS} {_COHORT_FROM} "
                       f"WHERE o.icustay_id IN ({ids})").df()


def draw_gold_cohort(pool, n, seed, exclude_subjects=()):
    """n stays, one per patient, balanced over the four outcome x length cells."""
    import numpy as np

    died = pool.death_h.notna() & (pool.death_h <= pool.los_h)
    long_stay = pool.los_h >= 96
    frame = pool.assign(stratum=np.select(
        [died & ~long_stay, died & long_stay, ~died & ~long_stay],
        ["D_short", "D_long", "S_short"], default="S_long"))
    frame = frame[~frame.subject_id.isin(set(exclude_subjects))]
    frame = frame.sort_values(["subject_id", "icustay_id"]).drop_duplicates("subject_id")
    rng = np.random.default_rng(seed)
    quota, picked = {k: n // len(GOLD_STRATA) for k in GOLD_STRATA}, []
    for extra in range(n - sum(quota.values())):
        quota[list(GOLD_STRATA)[extra % len(GOLD_STRATA)]] += 1
    groups = {k: frame[frame.stratum == k].sort_values("icustay_id") for k in GOLD_STRATA}
    short = 0
    for key, group in groups.items():                 # short cells first, then refill
        k = min(quota[key], len(group))
        short += quota[key] - k
        rows = group.iloc[np.sort(rng.choice(len(group), size=k, replace=False))]
        picked.append(rows.assign(stratum_description=GOLD_STRATA[key],
                                  stratum_size=len(group),
                                  inclusion_probability=k / len(group) if len(group) else None))
    drawn = pd.concat(picked, ignore_index=True)
    if short:                                          # spread the shortfall over the rest
        rest = frame[~frame.icustay_id.isin(set(drawn.icustay_id))].sort_values("icustay_id")
        k = min(short, len(rest))
        extra = rest.iloc[np.sort(rng.choice(len(rest), size=k, replace=False))]
        drawn = pd.concat([drawn, extra.assign(
            stratum_description=extra.stratum.map(GOLD_STRATA),
            stratum_size=None, inclusion_probability=None)], ignore_index=True)
    return drawn.sort_values(["stratum", "icustay_id"]).reset_index(drop=True)


def anchor_for(stay):
    """The first documented qualifying change; the window grid brackets it.

    ``C_quiet`` has none, so it gets the midpoint of the stay.  That keeps the
    grid shape identical across strata: a label difference then cannot be an
    artefact of where the windows were placed.
    """
    candidates = [stay[c] for c in ("vent_h", "vaso_h", "sepsis_h", "death_h")
                  if stay.get(c) is not None and not pd.isna(stay[c]) and stay[c] >= 0]
    if candidates:
        return min(candidates) * 60.0, "first_panel_onset"
    return stay["los_h"] * 60.0 / 2, "sham_midpoint_no_onset"


def realicu_windows(los_min, stop_min=None, review_stride_h=REVIEW_STRIDE_H,
                    marker_minutes=()):
    """Contiguous 30-minute windows, RealICU's generation grid.

    ``stop_min`` is the first outcome-revealing moment (death, ICU discharge).
    No window may end after it.

    The review subsample is a two-hourly stride **plus** every window holding a
    documented event and its immediate neighbours. A bare stride does not work:
    on the pilot's own first patient the vasopressor start (762.6 min) and the
    intubation (795.6 min) both land in windows the stride skips, so a panel
    working the subsample would never see the moment the patient deteriorated.
    This local review selection differs from RealICU-Gold's action-density
    sampling; it must not be described as the paper's exact protocol.
    """
    size = REALICU["current_window_hours"] * 60
    step = REALICU["window_step_hours"] * 60
    limit = min(los_min, stop_min) if stop_min is not None else los_min
    every = max(1, round(review_stride_h * 60 / step))
    windows, start, index = [], 0.0, 0
    while start + size <= limit:
        end = start + size
        windows.append({
            "window_id": f"w{int(end):05d}",
            "start_min": int(start), "end_min": int(end),
            "is_anchor_window": False,
            "in_review_subsample": index % every == 0,
            "holds_documented_event": False,
        })
        start += step
        index += 1
    for position, window in enumerate(windows):
        if not any(window["start_min"] <= m < window["end_min"]
                   for m in marker_minutes):
            continue
        window["holds_documented_event"] = True
        for neighbour in windows[max(0, position - 1):position + 2]:
            neighbour["in_review_subsample"] = True
    return windows


def windows_for(anchor_min, los_min, count=6):
    """[start,end) windows, decision at end. Anchor-bracketing takes priority."""
    last = int(los_min // 30) * 30
    edge = min(int(anchor_min // 30) * 30 + 30, last)
    ends = []
    priority = [edge - 60, edge - 30, edge, edge + 30, 120, 240]
    priority += [int(last * f // 30) * 30 for f in (0.2, 0.4, 0.6, 0.8)] + [last]
    for end in priority:
        if len(ends) == count:
            break
        if 30 <= end <= last and end not in ends:
            ends.append(end)
    return [{"window_id": f"w{end:05d}", "start_min": end - 30, "end_min": end,
             "is_anchor_window": end == edge}
            for end in sorted(ends)], edge


# ---------------------------------------------------------------------------
# Events
# ---------------------------------------------------------------------------

def _minutes(value, origin):
    stamp = pd.to_datetime(value, errors="coerce")
    return None if pd.isna(stamp) else round((stamp - origin).total_seconds() / 60, 1)


def _clean(value):
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        return round(number, 4) if math.isfinite(number) else None
    # convert_mimic_iii_to_parquet stringified some null unit columns, so the
    # literal "None" arrives as text. Treat the placeholders as absent.
    text = str(value).strip()
    return None if text.casefold() in ("", "none", "nan", "null") else text


def _slug(name, taken):
    """Four characters of every word, capped at 24.

    Taking only the first three words merged "Systolic blood pressure
    (arterial)" with "... (non-invasive)" into one key plus a bare numeric
    suffix, which left the invasive/non-invasive distinction readable only via
    the dictionary. For a blood pressure that is not an acceptable place to
    make the reader look something up.
    """
    base = "".join(c if c.isalnum() else "_" for c in name.lower()).strip("_")
    parts = [p for p in base.split("_") if p]
    short = "".join(p[:4] for p in parts)[:24] or "k"
    candidate, n = short, 1
    while candidate in taken and taken[candidate] != name:
        n += 1
        candidate = f"{short}{n}"
    taken[candidate] = name
    return candidate


#: The agent's NursingAssessment label fragments and its non-finding fragments (agent/src/mimic_fetch.py
#: NURSING_ASSESSMENT_PATTERNS, NON_FINDING_FRAGMENTS) as they stood when payload v4 was frozen (2026-12-04,
#: protocol/oracle_freeze_v2.json, which pins their hash). Payload v3 (information parity, 2026-11-27) gives the Oracle
#: the unmapped chart items the agent's NursingAssessment prints. Until the freeze they were read from the agent's
#: file at build time, so an edit there changed the Oracle's payload; now the agent may print more (2026-12-04: every
#: chart item of the Oracle's supplement categories) without touching the frozen Oracle.
V4_NURSING_FRAGMENTS = (
    "gcs", "glasgow", "coma scale", "level of consciousness", "orientation", "riker", "rass", "sedation", "pupil",
    "speech", "follows commands", "mental status", "heart rhythm", "ectopy", "pulse", "capillary refill",
    "skin color", "edema", "temperature extremities", "breath sounds", "respiratory pattern", "cough", "secretion",
    "sputum", "chest tube", "o2 delivery device", "airway", "ett ", "bowel sounds", "abdominal", "stool", "gi tube",
    "diet", "urine appearance", "urine color", "urine source", "bladder", "skin integrity", "impaired skin", "wound",
    "dressing", "site appear", "iv site", "line site", "pain level", "pain score", "pain present", "restraint",
    "safety measures", "side rails", "risk for falls",
)
V4_NON_FINDING_FRAGMENTS = ("alarm", "set)", " set", "tank", "previous weight", "calprevflg", "desat limit",
                            "alarm source")


def _agent_nursing_fragments():
    """The frozen copy above (the name stays from when it was read from the agent's file)."""
    return V4_NURSING_FRAGMENTS, V4_NON_FINDING_FRAGMENTS


def _is_nursing_item(label, fragments, non_finding):
    low = str(label or "").casefold()
    return any(f in low for f in fragments) and not any(f in low for f in non_finding)


def fetch_events(con, stay, concepts, culture_availability=False, parity=False):
    """One ordered stream. ``a`` is when the whole row became known, or None.

    ``culture_availability`` (an antimicrobial pilot, 2026-11-06; off by default, so the
    B.Sc. payloads are unchanged): a timed culture row gets the MIMIC-IV median turnaround of its
    stage as ``a`` - no growth, organism or susceptibilities - and a positive blood culture also
    carries ``flag_a``, when the bottle was typically reported positive. The agent and the console
    use the same turnarounds (mimic_availability.micro_delays). Date-only rows stay unknown.
    """
    intime, hadm, icustay = stay["intime"], int(stay["hadm_id"]), int(stay["icustay_id"])
    lab_floor = intime - pd.Timedelta(minutes=LAB_LOOKBACK_MIN)
    out, dictionary, slugs, counts, dropped = [], {}, {}, Counter(), Counter()

    def emit(source, row_id, t, a, name, value, unit, extra=None):
        if t is None:
            dropped[source + ":no_clinical_time"] += 1
            return
        key = _slug(name, slugs)
        dictionary[key] = name
        event = {"id": f"e{len(out) + 1}", "t": t, "a": a, "k": key,
                 "v": value, "u": unit, **(extra or {})}
        event["src"] = f"{source}:{row_id}"
        out.append(event)
        counts[source] += 1

    chart = con.execute("""
        SELECT c.row_id, c.itemid, c.charttime, c.storetime, c.value, c.valuenum,
               c.valueuom, c.warning, c.error, d.label, d.category, d.param_type
        FROM CHARTEVENTS c JOIN D_ITEMS d USING (itemid)
        WHERE c.icustay_id = ? ORDER BY c.charttime, c.row_id""",
        [icustay]).df()
    fragments, non_finding = _agent_nursing_fragments() if parity else ((), ())
    for row in chart.to_dict("records"):
        if row.get("error") == 1:
            dropped["CHARTEVENTS:error_flag"] += 1
            continue
        concept = concepts.concept_for(int(row["itemid"]))
        if concept is None:
            if _clean(row["category"]) not in SUPPLEMENT_CATEGORIES and not (
                    parity and _clean(row["category"]) != "Labs"
                    and _is_nursing_item(row["label"], fragments, non_finding)):
                dropped["CHARTEVENTS:unmapped_item_excluded_category"] += 1
                continue
            value = _clean(row["valuenum"])
            if value is None:
                value = _clean(row["value"])
            if value is None:
                dropped["CHARTEVENTS:supplement_no_value"] += 1
                continue
            t = _minutes(row["charttime"], intime)
            store = _minutes(row["storetime"], intime)
            emit("CHARTEVENTS", int(row["row_id"]), t,
                 None if store is None else max(t, store), _clean(row["label"]),
                 value, _clean(row["valueuom"]), {"sup": 1})
            counts["CHARTEVENTS_supplement"] = counts["CHARTEVENTS_supplement"] + 1
            counts["CHARTEVENTS"] -= 1
            continue
        raw = row["value"] if concept.textual else row["valuenum"]
        if raw is None or (not isinstance(raw, str) and pd.isna(raw)):
            dropped["CHARTEVENTS:no_value"] += 1
            continue
        if not concept.textual:
            raw = concept.convert.get(int(row["itemid"]), float)(float(raw))
            if concept.valid_range and not (
                    concept.valid_range[0] <= raw <= concept.valid_range[1]):
                dropped["CHARTEVENTS:out_of_range"] += 1
                continue
        t = _minutes(row["charttime"], intime)
        store = _minutes(row["storetime"], intime)
        extra = {}
        if row.get("warning") == 1:
            extra["warning"] = 1
        emit("CHARTEVENTS", int(row["row_id"]), t,
             None if store is None else max(t, store), concept.name,
             _clean(raw), concept.unit or None, extra)

    lab = con.execute("""
        SELECT l.row_id, l.charttime, l.value, l.valuenum, l.valueuom, l.flag,
               d.label, d.fluid
        FROM LABEVENTS l JOIN D_LABITEMS d USING (itemid)
        WHERE l.hadm_id = ? AND l.charttime >= ? ORDER BY l.charttime, l.row_id""",
        [hadm, lab_floor]).df()
    # LABEVENTS runs an hour behind the rest of the record for most of the year (#784):
    # each row goes onto the ICU chart's clock, and a result MetaVision copied into the
    # chart gets its real availability, the copy's storetime (mimic_availability).
    availability = load_availability()
    real = availability.lab_result_times(icustay)
    clock_shift = availability.lab_clock_shift(
        icustay, [_minutes(c, intime) for c in lab["charttime"]])
    for row, shift in zip(lab.to_dict("records"), clock_shift):
        value = _clean(row["valuenum"])
        if value is None:
            value = _clean(row["value"])
        if value is None:
            dropped["LABEVENTS:no_value"] += 1
            continue
        own = real.get(int(row["row_id"]))
        if own:
            shift = own[0]
        extra = {"flag": _clean(row["flag"])} if _clean(row["flag"]) else {}
        # The laboratory's own range (MIMIC-IV, same lab), where it reported one.
        ref = concepts.reference_range(_clean(row["label"]), _clean(row["fluid"]),
                                       _clean(stay["gender"]))
        if ref is not None:
            extra["ref"] = [ref[0], ref[1]]
        name = f'{_clean(row["label"])} ({_clean(row["fluid"])})'
        # LABEVENTS has no storetime: availability is the copy's, or unknown.
        t = _minutes(row["charttime"], intime)
        t = None if t is None else t + shift
        emit("LABEVENTS", int(row["row_id"]), t,
             None if own is None or t is None else t + own[1], name, value,
             _clean(row["valueuom"]), extra)

    era = str(stay["dbsource"])
    if era != "carevue":
        inputs = con.execute("""
            SELECT i.row_id, i.starttime, i.endtime, i.storetime, i.amount,
                   i.amountuom, i.rate, i.rateuom, i.statusdescription,
                   i.cancelreason, i.patientweight, i.linkorderid, i.originalamount, d.label
            FROM INPUTEVENTS_MV i JOIN D_ITEMS d USING (itemid)
            WHERE i.icustay_id = ? ORDER BY i.starttime, i.row_id""", [icustay]).df()
        start_col, needs_cancel = "starttime", True
    else:
        inputs = con.execute("""
            SELECT i.row_id, i.charttime AS starttime, NULL AS endtime, i.storetime,
                   i.amount, i.amountuom, i.rate, i.rateuom,
                   NULL AS statusdescription, NULL AS cancelreason,
                   NULL AS patientweight, NULL AS linkorderid, NULL AS originalamount, d.label
            FROM INPUTEVENTS_CV i JOIN D_ITEMS d USING (itemid)
            WHERE i.icustay_id = ? ORDER BY i.charttime, i.row_id""", [icustay]).df()
        start_col, needs_cancel = "starttime", False
    for row in inputs.to_dict("records"):
        if needs_cancel and (_clean(row["statusdescription"]) == "Rewritten"
                             or row.get("cancelreason") in (1, 2)):
            dropped["INPUTEVENTS:rewritten_or_cancelled"] += 1
            continue
        t = _minutes(row[start_col], intime)
        store = _minutes(row["storetime"], intime)
        end = _minutes(row["endtime"], intime)
        # The row states an interval total, so nothing in it is known before
        # the interval ends and the order is filed.
        known = None if store is None else max(t or 0, store, end if end is not None else -1e9)
        extra = {}
        if end is not None:
            extra["end"] = end
        if _clean(row["rate"]) is not None:
            extra["rate"] = _clean(row["rate"])
            extra["rate_unit"] = _clean(row["rateuom"])
        if _clean(row["statusdescription"]):
            extra["status"] = _clean(row["statusdescription"])
        # One order across its rate changes, for a running infusion's trend; and, without a
        # rate, the dose it was started with - its amount is only known once it ended
        # (label_review_gui._running_at, 2026-10-30).
        if _clean(row["linkorderid"]) is not None:
            extra["order"] = int(row["linkorderid"])
        if extra.get("rate") is None and _clean(row["originalamount"]) is not None:
            extra["original_amount"] = _clean(row["originalamount"])
        emit("INPUTEVENTS", int(row["row_id"]), t, known, f'IN {_clean(row["label"])}',
             _clean(row["amount"]), _clean(row["amountuom"]), extra)

    output = con.execute("""
        SELECT o.row_id, o.charttime, o.storetime, o.value, o.valueuom, o.iserror,
               d.label FROM OUTPUTEVENTS o JOIN D_ITEMS d USING (itemid)
        WHERE o.icustay_id = ? ORDER BY o.charttime, o.row_id""", [icustay]).df()
    for row in output.to_dict("records"):
        if row.get("iserror") == 1:
            dropped["OUTPUTEVENTS:error_flag"] += 1
            continue
        t = _minutes(row["charttime"], intime)
        store = _minutes(row["storetime"], intime)
        emit("OUTPUTEVENTS", int(row["row_id"]), t,
             None if store is None else max(t, store), f'OUT {_clean(row["label"])}',
             _clean(row["value"]), _clean(row["valueuom"]))

    if era != "carevue":
        proc = con.execute("""
            SELECT p.row_id, p.starttime, p.endtime, p.storetime, p.value,
                   p.valueuom, p.location, p.statusdescription, p.cancelreason,
                   d.label FROM PROCEDUREEVENTS_MV p JOIN D_ITEMS d USING (itemid)
            WHERE p.icustay_id = ? ORDER BY p.starttime, p.row_id""", [icustay]).df()
        for row in proc.to_dict("records"):
            if (_clean(row["statusdescription"]) == "Rewritten"
                    or row.get("cancelreason") in (1, 2)):
                dropped["PROCEDUREEVENTS:rewritten_or_cancelled"] += 1
                continue
            t = _minutes(row["starttime"], intime)
            store = _minutes(row["storetime"], intime)
            end = _minutes(row["endtime"], intime)
            known = None if store is None else max(t or 0, store,
                                                   end if end is not None else -1e9)
            extra = {k: v for k, v in (("end", end),
                                       ("location", _clean(row["location"])),
                                       ("status", _clean(row["statusdescription"])))
                     if v is not None}
            emit("PROCEDUREEVENTS", int(row["row_id"]), t, known,
                 f'PROC {_clean(row["label"])}', _clean(row["value"]),
                 _clean(row["valueuom"]), extra)

    micro = con.execute("""
        SELECT row_id, chartdate, charttime, spec_type_desc, org_name, ab_name,
               interpretation FROM MICROBIOLOGYEVENTS
        WHERE hadm_id = ? ORDER BY coalesce(charttime, chartdate), row_id""",
        [hadm]).df()
    for row in micro.to_dict("records"):
        t = _minutes(row["charttime"], intime)
        date_only = t is None
        if date_only:
            t = _minutes(row["chartdate"], intime)
        extra = {k: v for k, v in (("organism", _clean(row["org_name"])),
                                   ("antibiotic", _clean(row["ab_name"])),
                                   ("interpretation", _clean(row["interpretation"])),
                                   ("date_only", 1 if date_only else None))
                 if v is not None}
        # No storetime column; a culture result is also not known when sampled.
        known = None
        if culture_availability and not date_only:
            av = load_availability()
            delays = av.micro_delays(row["spec_type_desc"])
            stage = ("sensitivities" if "antibiotic" in extra else
                     "organism" if "organism" in extra else "negative_final")
            known = round(t + delays[stage], 1)
            if "organism" in extra and av.micro_class(row["spec_type_desc"]) == "blood_culture":
                extra["flag_a"] = round(t + delays["positive_flag"], 1)
        emit("MICROBIOLOGY", int(row["row_id"]), t, known,
             f'CULTURE {_clean(row["spec_type_desc"])}', "collected", None, extra)

    if parity:
        # Payload v3 (information parity, 2026-11-27): what the agent reads and v2 did not carry.
        # Medication orders are dated without a time; like the agent, known once their day has passed.
        orders = con.execute(f"""
            SELECT row_id, startdate, enddate, drug, dose_val_rx, dose_unit_rx, route
            FROM '{PARQUET / 'PRESCRIPTIONS.parquet'}' WHERE hadm_id = ? ORDER BY startdate, row_id""",
            [hadm]).df()
        for row in orders.to_dict("records"):
            t = _minutes(row["startdate"], intime)
            if t is None:
                dropped["PRESCRIPTIONS:no_date"] += 1
                continue
            dose = " ".join(x for x in (_clean(row["dose_val_rx"]), _clean(row["dose_unit_rx"]),
                                         _clean(row["route"])) if x)
            end = _minutes(row["enddate"], intime)
            emit("PRESCRIPTIONS", int(row["row_id"]), t, t + 1440, "Medication order",
                 f'{_clean(row["drug"])} {dose}'.strip(), None,
                 {"date_only": 1, **({"end_day": end} if end is not None else {})})
        services = con.execute(f"""
            SELECT row_id, transfertime, prev_service, curr_service
            FROM '{PARQUET / 'SERVICES.parquet'}' WHERE hadm_id = ? ORDER BY transfertime, row_id""",
            [hadm]).df()
        for row in services.to_dict("records"):
            t = _minutes(row["transfertime"], intime)
            emit("SERVICES", int(row["row_id"]), t, t, "Hospital service", _clean(row["curr_service"]), None,
                 {"previous": _clean(row["prev_service"])} if _clean(row["prev_service"]) else None)

    out.sort(key=lambda e: (e["t"], e["src"]))
    for index, event in enumerate(out, 1):
        event["id"] = f"e{index}"
    return out, dictionary, dict(counts), dict(dropped)


def monitor_records(con, stay, windows, end_min):
    """Payload v3: the monitor as the agent reads it (icu_gold.monitor_view), whole stay in hindsight.

    One citable record per monitored half hour (vital line and ECG line; t = its first minute, a = its last minute,
    so the window's own half hour counts as available at the window end, as it is for the agent), and one block of
    raw minutes for the two and a half hours before each requested window end (id ``r<window_id>``; one hour in payload
    v3). The nurse-charted rhythm is
    read without an availability cut (hindsight, like every Oracle record)."""
    minutes = monitor_data.load_minutes(int(stay["icustay_id"]), build_if_missing=False)
    if minutes is None or minutes.empty:
        return [], []
    chart = con.execute("""SELECT itemid, charttime, storetime, value, error FROM CHARTEVENTS
                           WHERE icustay_id = ? AND itemid = ?""",
                        [int(stay["icustay_id"]), monitor_data.RHYTHM_ITEMID]).df()
    rhythm = monitor_data.rhythm_rows(chart, stay["intime"])
    vit = minutes[[c for c in monitor_data.VITALS if c in minutes]].notna().any(axis=1)
    if not vit.any():
        return [], []
    first = int(vit[vit].index.min())
    end = int(math.ceil(end_min / 30.0) * 30)
    ends = sorted({int(w["end_min"]) for w in windows})
    view = monitor_view.build(minutes[minutes.index < end], (first // 30) * 30, end, rhythm=rhythm,
                              raw_ends=ends, admission_clock=None)
    lines, raw = [], []
    for start, stop, text in monitor_view.half_hour_lines(view):
        if text.endswith("| no monitor recording"):
            continue
        lines.append({"id": f"m{len(lines) + 1}", "t": start, "a": stop - 1, "text": text})
    for w in windows:
        w_end = int(w["end_min"])
        # The block holds what the agent reads at the window end, byte for byte: its cuff readings come from the
        # minutes before the end only. Over the whole stay a reading in the last minute took its three values from up
        # to two minutes later (they arrive spread out; monitor_view.cuff_readings), seen in 1 of 79 check windows
        # (agent/tools/oracle_text_parity_check.py, 2026-12-04; fixed before the freeze).
        cut = dataclasses.replace(view, cuff=monitor_view.cuff_readings(minutes[minutes.index < w_end]))
        raw.append({"id": f"r{w['window_id']}", "window_id": w["window_id"],
                    "t": w_end - monitor_view.RAW_MINUTES,
                    "a": w_end - 1, "text": monitor_view.raw_block(cut, w_end)})
    return lines, raw


def fetch_notes(con, stay):
    """Whole-admission notes plus prior-admission discharge summaries.

    RealICU's ``use_discharge_summary_for_history`` with
    ``num_discharge_summaries: 2`` builds its baseline history from *earlier*
    reports, keeping the current stay's own summary separate. Prior summaries
    are genuinely available at ICU admission - they were filed before it - so
    they are the one class of discharge summary that is not hindsight.
    """
    intime = stay["intime"]
    frame = con.execute("""
        WITH this_admission AS (
            SELECT row_id, category, description, chartdate, charttime, storetime,
                   text, FALSE AS prior_admission
            FROM NOTEEVENTS
            WHERE hadm_id = ? AND (iserror IS NULL OR iserror <> 1)
        ), prior_summaries AS (
            SELECT n.row_id, n.category, n.description, n.chartdate, n.charttime,
                   n.storetime, n.text, TRUE AS prior_admission
            FROM NOTEEVENTS n JOIN ADMISSIONS a ON a.hadm_id = n.hadm_id
            WHERE n.subject_id = ? AND n.hadm_id <> ? AND a.dischtime < ?
              AND trim(n.category) = 'Discharge summary'
              AND (n.iserror IS NULL OR n.iserror <> 1)
            ORDER BY coalesce(n.charttime, n.chartdate::TIMESTAMP) DESC
            LIMIT ?
        )
        SELECT * FROM (SELECT * FROM this_admission UNION ALL
                       SELECT * FROM prior_summaries)
        ORDER BY coalesce(charttime, chartdate::TIMESTAMP), row_id""",
        [int(stay["hadm_id"]), int(stay["subject_id"]), int(stay["hadm_id"]),
         stay["intime"], REALICU["num_discharge_summaries"]]).df()
    notes, counts = [], Counter()
    for index, row in enumerate(frame.to_dict("records"), 1):
        category = _clean(row["category"]) or "unknown"
        policy = NOTE_AVAILABILITY.get(category, "unknown")
        charted = _minutes(row["charttime"], intime)
        stored = _minutes(row["storetime"], intime)
        date_only = charted is None
        t = charted if not date_only else _minutes(row["chartdate"], intime)
        if policy == "storetime":
            available = stored if stored is None or t is None else max(t, stored)
        elif policy == "charttime_proxy":
            available = None if date_only else charted
        else:
            available = None
        note = {"id": f"n{index}", "t": t, "a": available, "category": category,
                "description": _clean(row["description"]),
                "availability_basis": policy if not date_only else "unknown_date_only",
                "src": f'NOTEEVENTS:{int(row["row_id"])}',
                "text": row["text"] or ""}
        if date_only:
            note["date_only"] = True
        if row.get("prior_admission"):
            # Filed before this ICU admission, so knowable throughout it.
            note["prior_admission"] = True
            note["availability_basis"] = "prior_admission_end_of_chartdate"
            note["a"] = t if t is not None else None
        elif category in HINDSIGHT_ONLY_CATEGORIES:
            note["hindsight_only"] = True
        notes.append(note)
        counts[category] += 1
    return notes, dict(counts)


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------

def build(outdir: Path, prompt_char_budget=900_000, window_scheme="realicu",
          annotate_windows="all", cohort=None, selection=None, selection_seed=0,
          skip_oversize=False, monitored_only=False, culture_availability=False,
          alias_start=1, alias_digits=None, parity=False):
    """``cohort``/``selection``: an explicit list of stays (rows of eligible_pool,
    e.g. from draw_sample) and a record of how they were drawn. Default: the pilot's
    one stay per declared stratum.

    ``annotate_windows="explicit"``: each cohort row names its own ``window_ends_min`` (the Dr.
    med. pilot picks windows around the antibiotic start). ``culture_availability``: see
    :func:`fetch_events`.

    ``parity`` (information parity, 2026-11-27; the planning note PLAN_PARITY.md step 4): payload ``icu-gold-v4`` for
    prompt v9 (``icu-gold-v3``/v8 until 2026-12-03, with one-hour minute blocks) - adds the monitor half-hour lines and
    ECG lines (icu_gold.monitor_view, the agent's words), the raw
    minutes before each requested window end, the medication orders, the nursing chart items the agent's
    NursingAssessment prints, the hospital service and the ICU admission clock time. Off by default: v2/v7 unchanged."""
    con = connect()
    concepts, concept_hash = load_concepts()
    cohort = select_cohort(con) if cohort is None else cohort
    outdir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "version": VERSION_V4 if parity else VERSION,
        "source_class": "credentialed_full_release",
        "source_directory": str(PARQUET),
        "concept_map_sha256": concept_hash,
        "onsets_sha256": hashlib.sha256(ONSETS.read_bytes()).hexdigest(),
        "splits_sha256": hashlib.sha256(SPLITS.read_bytes()).hexdigest(),
        "strata": ({k: v[0] for k, v in STRATA.items()} if selection is None
                   else SAMPLE_STRATA),
        "window_scheme": window_scheme,
        "gold_sampling": (dict(GOLD, monitored_only=monitored_only)
                          if window_scheme == "realicu_gold" else None),
        "gold_stay_filter": (" ".join(GOLD_STAY_FILTER.split())
                             if window_scheme == "realicu_gold" else None),
        "annotate_windows": annotate_windows,
        "culture_availability": ("MICROBIOLOGY a = specimen time + MIMIC-IV median turnaround of the "
                                 "row's stage; flag_a on positive blood cultures"
                                 if culture_availability else None),
        "realicu_window_params": REALICU,
        "review_stride_hours": REVIEW_STRIDE_H,
        "base_filter": " ".join(BASE_FILTER.split()),
        "monitor_rule": {
            "coverage_table": str(MONITOR_WINDOWS),
            "coverage_sha256": hashlib.sha256(MONITOR_WINDOWS.read_bytes()).hexdigest(),
            "coverage_tables": {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in MONITOR_WINDOWS_PARTS if p.exists()},
            "window_monitored_if_minutes_at_least": MONITOR_MIN_MINUTES,
            "min_span_h": MONITOR_MIN_SPAN_H,
            "labelled": "the longest contiguous run of monitored 30-minute windows; "
                        "no gap is bridged",
        },
        "strata_without_eligible_stay": (sorted(set(STRATA) - {c["stratum"] for c in cohort})
                                         if selection is None else []),
        "note_availability_policy": NOTE_AVAILABILITY,
        "chart_supplement_categories": list(SUPPLEMENT_CATEGORIES),
        "lab_lookback_min": LAB_LOOKBACK_MIN,
        "selection": selection if selection is not None else
                     "One stay per declared stratum, first by subject_id. "
                     "Enriched on purpose: a pipeline test, not a prevalence sample.",
        "limitations": [
            ("Three stays from one enriched, deliberately non-representative draw"
             if selection is None else
             "Seeded, event-enriched draw: prevalence needs the recorded inclusion "
             "probabilities"),
            "Waveform-cohort stays are all MetaVision; CareVue is untested here",
            "The chart supplement is category-driven, so it is MetaVision-only: D_ITEMS.category is NULL for almost every CareVue row",
            "LABEVENTS has no storetime, so lab availability is unknown by construction",
            "Radiology availability uses charttime as a declared proxy",
            "Teacher context only; no online student features and no LightGBM training",
            "Most eligible stays have no nursing or physician notes (waveform cohort: "
            "2% of MICU/CSRU, 0.3% of TSICU stays); the teacher reads structured data, "
            "radiology and the hindsight discharge summary",
            "Silver labels: no independent clinician adjudication",
        ],
        "patients": [],
    }
    # alias_start / alias_digits: extending a drawn set (official test 80 -> 100, 2026-11-20) keeps the
    # existing aliases p01..p80 and numbers the added stays on from p81.
    digits = alias_digits or (3 if len(cohort) > 99 else 2)
    for index, stay in enumerate(cohort, alias_start):
        # A cohort row may bring its alias (rebuilding an official set in a new payload version keeps its aliases,
        # 2026-12-04), else it is numbered.
        alias = stay.get("alias") or f"p{index:0{digits}d}_{stay['stratum']}"
        events, dictionary, counts, dropped = fetch_events(con, stay, concepts,
                                                           culture_availability, parity=parity)
        notes, note_counts = fetch_notes(con, stay)
        anchor_min, anchor_kind = anchor_for(stay)
        los_min = float(stay["los_h"]) * 60.0
        # Local stop rule: the earlier of death and ICU discharge.
        death_min = (None if pd.isna(stay["death_h"])
                     else float(stay["death_h"]) * 60.0)
        stop_min = min([x for x in (los_min, death_min) if x is not None])
        markers = [float(stay[key + "_h"]) * 60.0
                   for key in ("vent", "vaso", "sepsis", "death")
                   if not pd.isna(stay[key + "_h"]) and float(stay[key + "_h"]) >= 0]
        if window_scheme in ("realicu", "realicu_gold"):
            grid = realicu_windows(los_min, stop_min, marker_minutes=markers)
            edge = next((w["end_min"] for w in grid
                         if w["start_min"] <= anchor_min < w["end_min"]), None)
            for window in grid:
                window["is_anchor_window"] = window["end_min"] == edge
                window["in_monitored_span"] = in_span(window, stay)
            # Dense grid, local review sampling (stride plus neighbours). Annotating
            # all 41-116 windows of a stay in one request spends most of the
            # output on windows no physician will read; "review" asks only for
            # the subsample the panel sees, "all" is for training targets.
            # Either way only the monitored span is requested (MONITOR_MIN_SPAN_H);
            # the grid keeps every window for the console's trajectory strip.
            if window_scheme == "realicu_gold":
                # RealICU's own selection; no monitor requirement, no event anchoring.
                for window in grid:
                    window["in_review_subsample"] = False
                windows = gold_windows(grid, events, seed=selection_seed,
                                       stay_key=stay["icustay_id"],
                                       monitored_only=monitored_only)
            elif annotate_windows == "explicit":
                # Windows named by the caller, monitored or not; the grid still decides
                # where a window may end (never after discharge or death).
                wanted = {int(x) for x in stay["window_ends_min"]}
                windows = [w for w in grid if w["end_min"] in wanted]
            elif annotate_windows.startswith("span:"):
                # "span:<first start>-<last end>", minutes: every monitored window
                # between, for a dense run on the stretch of a stay that matters
                # (the development bleed case, 2026-10-01) without labelling all of it
                lo, hi = (int(x) for x in annotate_windows[5:].split("-"))
                windows = [w for w in grid if w["in_monitored_span"]
                           and lo <= w["start_min"] and w["end_min"] <= hi]
            else:
                windows = [w for w in grid if w["in_monitored_span"]
                           and (annotate_windows == "all" or w["in_review_subsample"])]
        else:
            grid = None
            windows, edge = windows_for(anchor_min, los_min)
            windows = [w for w in windows if in_span(w, stay)]
        age = float(stay["age"])
        payload = {
            "version": VERSION,
            "patient_alias": alias,
            "sex": _clean(stay["gender"]),
            "age_years": ">=90 (de-identified)" if age >= 90 else int(age),
            "care_system": _clean(stay["dbsource"]),
            "first_care_unit": _clean(stay["first_careunit"]),
            "admission_diagnosis_text": _clean(stay["diagnosis"]),
            "icu_admission_offset_from_hospital_admission_min":
                _minutes(stay["admittime"], stay["intime"]),
            "icu_duration_min_teacher_only": round(los_min, 1),
            "context_scope":
                "Mapped chart concepts in canonical units plus a category-selected "
                f"supplement in source units, all labs from {LAB_LOOKBACK_MIN / 60:g}h "
                "before ICU admission, "
                "infusions, outputs, procedures and cultures for the stay, plus "
                "every note of the hospital admission including any discharge "
                "summary. Full-stay hindsight by design.",
            "availability_policy":
                "Events: max(clinical, storetime) where storetime exists, else "
                "unknown. Labs: the result time of their ICU-chart copy where one "
                "exists, else unknown. Cultures and date-only notes: unknown. Radiology "
                "notes: charttime as a declared proxy. Notes: see availability_basis."
                if not culture_availability else
                "Events: max(clinical, storetime) where storetime exists, else "
                "unknown. Labs: the result time of their ICU-chart copy where one "
                "exists, else unknown. Cultures: the typical turnaround of each row's "
                "stage (see the time contract). Date-only notes: unknown. Radiology "
                "notes: charttime as a declared proxy. Notes: see availability_basis.",
            "lab_clock": LAB_CLOCK,
            "windows": windows,
            "dictionary": dictionary,
            "events": events,
            "notes": notes,
        }
        if parity:
            payload["version"] = VERSION_V4          # v3 + minute blocks of 150 minutes (2026-12-03)
            payload["icu_admission_clock"] = pd.Timestamp(stay["intime"]).strftime("%H:%M")
            payload["context_scope"] = (
                "Mapped chart concepts in canonical units, a category-selected supplement and the nursing "
                "assessment items in source units, all labs from "
                f"{LAB_LOOKBACK_MIN / 60:g}h before ICU admission, infusions, outputs, procedures, cultures, "
                "medication orders and the hospital service for the stay, the bedside monitor as half-hour lines "
                "with an ECG line plus every minute of the two and a half hours before each requested window end, "
                "plus every note of the hospital admission including any discharge summary. Full-stay hindsight "
                "by design.")
            # Until 2026-12-04 this sentence still said "the hour" (payload v3) while prompt v9 and the blocks
            # said two and a half hours; no v4 payload had been sent then.
            assert monitor_view.RAW_MINUTES == 150, "context_scope and prompt v9 name two and a half hours"
            payload["monitor"], payload["monitor_raw"] = monitor_records(con, stay, windows, stop_min)
        if grid is not None:
            # Display only, for the review console's trajectory strip. Not sent
            # to the model: format_prompt drops it alongside the event list.
            payload["grid"] = grid
        prompt = format_prompt(payload)
        oversize = len(prompt) > prompt_char_budget
        if oversize and skip_oversize:
            # A stay whose full-stay context does not fit the request budget is
            # dropped from the draw rather than sent truncated; recorded so the
            # sampled cohort can be described as what it is.
            manifest.setdefault("skipped_oversize", []).append(
                {"icustay_id": int(stay["icustay_id"]), "los_hours": round(los_min / 60, 1),
                 "prompt_characters": len(prompt)})
            continue
        folder = outdir / alias
        folder.mkdir(exist_ok=True)
        write_json(folder / "payload.json", payload)
        (folder / "prompt.txt").write_text(prompt)
        audit = [{**window,
                  "known_events": sum(is_available(e, window["end_min"]) for e in events),
                  "known_notes": sum(is_available(n, window["end_min"]) for n in notes),
                  "events_in_window": sum(window["start_min"] <= e["t"] < window["end_min"]
                                          for e in events),
                  "notes_in_window": sum(window["start_min"] <= n["t"] < window["end_min"]
                                         for n in notes if n["t"] is not None)}
                 for window in windows]
        write_json(folder / "availability_audit.json", audit)
        manifest["patients"].append({
            "alias": alias, "stratum": stay["stratum"],
            "stratum_description": stay["stratum_description"],
            "inclusion_probability": stay.get("inclusion_probability"),
            "subject_id": int(stay["subject_id"]), "hadm_id": int(stay["hadm_id"]),
            "icustay_id": int(stay["icustay_id"]), "split": "train",
            "care_system": _clean(stay["dbsource"]),
            "first_care_unit": _clean(stay["first_careunit"]),
            "los_hours": round(float(stay["los_h"]), 2),
            "panel_onsets_hours": {k: (None if pd.isna(stay[k + "_h"])
                                       else round(float(stay[k + "_h"]), 2))
                                   for k in ("death", "vent", "vaso", "sepsis", "aki")},
            "anchor_min": round(anchor_min, 1), "anchor_kind": anchor_kind,
            "anchor_window_end_min": edge,
            "outcome_stop_min": round(stop_min, 1),
            "monitored_span_min": [int(stay["span_start_min"]), int(stay["span_end_min"])],
            "review_window_ends_min": [w["end_min"] for w in windows
                                       if w.get("in_review_subsample")],
            "window_ends_min": [w["end_min"] for w in windows],
            "events": len(events), "notes": len(notes),
            "source_counts": counts, "dropped_counts": dropped,
            "note_counts": note_counts,
            "note_chars": sum(len(n["text"]) for n in notes),
            "prompt_characters": len(prompt),
            "prompt_over_budget": oversize,
            "payload_sha256": digest(payload),
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "audit": audit,
        })
    write_json(outdir / "manifest.json", manifest)
    return manifest
