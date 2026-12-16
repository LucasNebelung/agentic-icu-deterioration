"""
The five evaluation-panel labels, on the usable monitor cohort.

    python tools/build_panel_labels.py

The panel asks a physician (and the agent) five yes/no questions at an alarm:

    1. invasive ventilation started      within the next  6 h
    2. vasopressor or inotrope started   within the next  6 h
    3. Sepsis-3 criteria met             within the next 24 h
    4. AKI (creatinine KDIGO stage >= 1) within the next 24 h
    5. death                             within the next 48 h

Each question is only asked of a patient who does not already meet it.  These
replace FIDDLE's ARF / Shock / mortality_48h, which ask "at any point later in
the stay" and count BiPAP as respiratory failure.

Cohort
------
The usable monitor cohort of ``Cohort_And_Split_Flow.drawio``: stays with a
matched numerics record starting no later than intime + 4 h, LOS >= 8 h.
6,452 stays / 5,540 patients, cut by ``src/raw/cohort/splits.csv``.

Since 2026-09-25 the matched records (``lightgbm_deterioration_model/features/scripts/match_records.py``)
cover every MetaVision stay. Before, they covered FIDDLE's 21,769 stays only,
giving 5,919 stays / 5,118 patients (kept as ``panel_onsets_fiddle.parquet``);
the rebuild reproduces those 5,919 rows exactly.

Grid and counting
-----------------
Same contract as ``lightgbm_deterioration_model/features/scripts/build_grid.py``: an hourly grid from
t = 4 h to min(LOS, death), a row positive when the event falls in (t, t+H],
and a stay leaving an onset task at its own onset.  A stay whose event is at
or before 4 h never enters that task.

Label definitions, and every departure from the source they were taken from
---------------------------------------------------------------------------
Ventilation   mimic-code's MIMIC-IV ``ventilation`` status logic, which ports
              to MetaVision unchanged (same itemids 226732 / 223849):
              InvasiveVent or Tracheostomy episodes, >= 2 charted rows, split
              at a 14 h gap or a status change; plus PROCEDUREEVENTS_MV
              Invasive Ventilation / Intubation.  'Trach mask' is oxygen
              over a tracheostomy, not ventilation, and is not counted.
              Hamilton modes (229314) do not exist in MIMIC-III.
Vasoactive    FIDDLE's five vasopressors (norepinephrine, epinephrine,
              dopamine, vasopressin, phenylephrine) plus the inotropes
              dobutamine and milrinone (2026-09-14: a new inotrope is
              the same bedside escalation).  INPUTEVENTS_MV start time,
              'Rewritten' rows dropped as in mimic-code's dose tables.  Adding
              the inotropes means this task no longer equals FIDDLE Shock_4h.
Sepsis-3      mimic-code ``sepsis3``: SOFA >= 2 within 48 h before to 24 h
              after suspected infection; onset = the later of the two times.
              SOFA is mimic-code's hourly score with MIMIC-III inputs:
                * arterial blood gases by mimic-code's MIMIC-III rule
                  (``pivoted_bg_art``) - labelled ART, or unlabelled with the
                  published specimen model > 0.75.  Unlike mimic-code, a gas
                  labelled VEN/MIX is never promoted to arterial.
                * labs joined on hadm_id, as mimic-code does.
              Suspected infection needs *timed* antibiotics, and MIMIC-III
              PRESCRIPTIONS carries dates only (0% of start times are not
              midnight).  Antibiotic time therefore comes from INPUTEVENTS_MV
              order categories 08/09, with carrier fluids, antifungals and
              antivirals removed.  Consequence, stated: antibiotics given
              before the ICU are invisible, so suspicion can only start
              from a pre-ICU culture or an ICU dose.
AKI           KDIGO creatinine only: >= 0.3 mg/dL above the lowest value in
              the preceding 48 h, or >= 1.5x the lowest in the preceding 7
              days, over the whole admission.  Urine output is left out (on
              MIMIC-IV it alone flags 42% of stays within 24 h).  Baseline
              creatinine > 4 mg/dL excluded (YAIB aki.R exclusion 8).
Death         ADMISSIONS.deathtime - in-hospital death, which may fall after
              ICU discharge but within the 48 h window.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import duckdb
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

try:
    from paths import MIMIC3_PARQUET_DIR, RAW_DIR  # noqa: E402
except ImportError:  # python-dotenv missing in a bare interpreter
    MIMIC3_PARQUET_DIR = Path.home() / "!Developing_Code" / "Datasets" / "mimic-iii_parquet"
    RAW_DIR = REPO / "src" / "raw"

EWS = REPO.parent / "lightgbm_deterioration_model" / "features"
T0_H = 4

#: (column, horizon in hours) per panel question, in panel order.
TASKS = {
    "invasive_ventilation_6h": ("vent_h", 6),
    "vasopressor_inotrope_6h": ("vaso_h", 6),
    "sepsis3_24h": ("sepsis_h", 24),
    "aki_creatinine_24h": ("aki_h", 24),
    "death_48h": ("death_h", 48),
}

VASOPRESSORS = (221906, 221289, 221662, 222315, 221749)
INOTROPES = (221653, 221986)  # dobutamine, milrinone

#: mimic-code MIMIC-IV ``ventilation``: modes that mean an invasive ventilator.
INVASIVE_MODES = (
    "(S) CMV", "APRV", "APRV/Biphasic+ApnPress", "APRV/Biphasic+ApnVol", "APV (cmv)",
    "Ambient", "Apnea Ventilation", "CMV", "CMV/ASSIST", "CMV/ASSIST/AutoFlow",
    "CMV/AutoFlow", "CPAP/PPS", "CPAP/PSV", "CPAP/PSV+Apn TCPL", "CPAP/PSV+ApnPres",
    "CPAP/PSV+ApnVol", "MMV", "MMV/AutoFlow", "MMV/PSV", "MMV/PSV/AutoFlow", "P-CMV",
    "PCV+", "PCV+/PSV", "PCV+Assist", "PRES/AC", "PRVC/AC", "PRVC/SIMV", "PSV/SBT",
    "SIMV", "SIMV/AutoFlow", "SIMV/PRES", "SIMV/PSV", "SIMV/PSV/AutoFlow", "SIMV/VOL",
    "SYNCHRON MASTER", "SYNCHRON SLAVE", "VOL/AC",
)
SUPPLEMENTAL_O2 = (
    "Non-rebreather", "Face tent", "Aerosol-cool", "Venti mask ", "Medium conc mask ",
    "Ultrasonic neb", "Vapomist", "Oxymizer", "High flow neb", "Nasal cannula",
)

#: INPUTEVENTS_MV items in the antibiotic order categories that are not
#: antibacterials: carrier fluids, antifungals, antivirals, antiparasitics.
NOT_ANTIBACTERIAL = (
    220949, 225943, 225158, 225944,                 # D5W, Solution, NaCl 0.9%, sterile water
    225869, 225885, 225905, 225838, 225848,         # fluconazole, micafungin, voriconazole, AmBisome, caspofungin
    225837, 225873, 225871, 228003, 225903,         # acyclovir, ganciclovir, foscarnet, oseltamivir, valganciclovir
    225844, 225896,                                 # atovaquone, quinine
)


def q(values) -> str:
    return ", ".join("'" + v.replace("'", "''") + "'" for v in values)


def ids(values) -> str:
    return ", ".join(str(v) for v in values)


def build(con: duckdb.DuckDBPyConnection, pq: Path) -> None:
    t = lambda name: f"read_parquet('{pq / name}.parquet')"  # noqa: E731

    # -- cohort ------------------------------------------------------------
    con.execute(f"""
        CREATE TABLE coh AS
        WITH s AS (
            SELECT icustay_id, subject_id, min(start_vs_intime_h) AS first_h,
                   max(los_h) AS los_h
            FROM read_parquet('{EWS / 'cohort' / 'matched_records.parquet'}')
            GROUP BY 1, 2)
        SELECT s.icustay_id, s.subject_id, i.hadm_id, i.intime, i.outtime, s.los_h, sp.split
        FROM s
        JOIN {t('ICUSTAYS')} i ON i.icustay_id = s.icustay_id
        LEFT JOIN read_csv_auto('{RAW_DIR / 'cohort' / 'splits.csv'}') sp
               ON sp.subject_id = s.subject_id
        WHERE s.first_h <= {T0_H} AND s.los_h >= 8""")

    # One pass over CHARTEVENTS for every item the labels need.
    con.execute(f"""
        CREATE TABLE ce AS
        SELECT icustay_id, hadm_id, itemid, charttime, "value" AS val, valuenum
        FROM {t('CHARTEVENTS')}
        WHERE itemid IN (220045, 220052, 220181, 225312, 223900, 223901, 220739,
                         220277, 223835, 226732, 223849)
          AND coalesce(error, 0) <> 1
          AND hadm_id IN (SELECT hadm_id FROM coh)""")

    # -- ventilation episodes (mimic-code MIMIC-IV status logic) -------------
    con.execute(f"""
        CREATE TABLE vent_status AS
        SELECT icustay_id, charttime,
          CASE
            WHEN bool_or(itemid = 226732 AND val = 'Tracheostomy tube') THEN 'Tracheostomy'
            WHEN bool_or(itemid = 226732 AND val = 'Endotracheal tube')
              OR bool_or(itemid = 223849 AND val IN ({q(INVASIVE_MODES)})) THEN 'InvasiveVent'
            WHEN bool_or(itemid = 226732 AND val IN ('Bipap mask ', 'CPAP mask ')) THEN 'NonInvasiveVent'
            WHEN bool_or(itemid = 226732 AND val = 'High flow nasal cannula') THEN 'HFNC'
            WHEN bool_or(itemid = 226732 AND val IN ({q(SUPPLEMENTAL_O2)})) THEN 'SupplementalOxygen'
            WHEN bool_or(itemid = 226732 AND val = 'None') THEN 'None'
          END AS status
        FROM ce
        WHERE itemid IN (226732, 223849) AND icustay_id IN (SELECT icustay_id FROM coh)
        GROUP BY 1, 2""")
    con.execute("""
        CREATE TABLE vent_episodes AS
        WITH v0 AS (
            SELECT icustay_id, charttime, status,
                   lag(charttime) OVER (PARTITION BY icustay_id, status ORDER BY charttime) AS t_lag,
                   lead(charttime) OVER w AS t_lead,
                   lag(status) OVER w AS status_lag
            FROM vent_status WHERE status IS NOT NULL
            WINDOW w AS (PARTITION BY icustay_id ORDER BY charttime)),
        v1 AS (
            SELECT *, CASE WHEN status_lag IS NULL THEN 1
                           WHEN date_diff('hour', t_lag, charttime) >= 14 THEN 1
                           WHEN status_lag <> status THEN 1 ELSE 0 END AS new_event
            FROM v0),
        v2 AS (SELECT *, sum(new_event) OVER (PARTITION BY icustay_id ORDER BY charttime) AS seq FROM v1)
        SELECT icustay_id, min(charttime) AS starttime,
               max(CASE WHEN t_lead IS NULL OR date_diff('hour', charttime, t_lead) >= 14
                        THEN charttime ELSE t_lead END) AS endtime,
               max(status) AS status
        FROM v2 GROUP BY icustay_id, seq
        HAVING min(charttime) <> max(charttime)""")

    # -- onsets: ventilation, vasopressor, AKI -------------------------------
    con.execute(f"""
        CREATE TABLE onset AS
        SELECT icustay_id, 'vent' AS task, min(ts) AS ts FROM (
            SELECT icustay_id, starttime AS ts FROM vent_episodes
             WHERE status IN ('InvasiveVent', 'Tracheostomy')
            UNION ALL
            SELECT icustay_id, starttime FROM {t('PROCEDUREEVENTS_MV')}
             WHERE itemid IN (225792, 224385) AND icustay_id IN (SELECT icustay_id FROM coh))
        GROUP BY 1
        UNION ALL
        SELECT icustay_id, 'vaso', min(starttime) FROM {t('INPUTEVENTS_MV')}
         WHERE itemid IN ({ids(VASOPRESSORS + INOTROPES)}) AND statusdescription <> 'Rewritten'
           AND icustay_id IN (SELECT icustay_id FROM coh)
        GROUP BY 1""")

    con.execute(f"""
        CREATE TABLE creat AS
        SELECT hadm_id, charttime, valuenum AS v FROM {t('LABEVENTS')}
        WHERE itemid = 50912 AND valuenum > 0 AND valuenum <= 150
          AND hadm_id IN (SELECT hadm_id FROM coh)""")
    con.execute("""
        INSERT INTO onset
        WITH k AS (
            SELECT hadm_id, charttime, v,
              min(v) OVER (PARTITION BY hadm_id ORDER BY charttime
                           RANGE BETWEEN INTERVAL 48 HOURS PRECEDING AND CURRENT ROW) AS low48,
              min(v) OVER (PARTITION BY hadm_id ORDER BY charttime
                           RANGE BETWEEN INTERVAL 7 DAYS PRECEDING AND CURRENT ROW) AS low7d
            FROM creat)
        SELECT c.icustay_id, 'aki', min(k.charttime)
        FROM coh c JOIN k ON k.hadm_id = c.hadm_id
        WHERE k.v - k.low48 >= 0.3 OR k.v >= 1.5 * k.low7d
        GROUP BY 1""")
    con.execute("""
        CREATE TABLE baseline AS
        WITH f AS (SELECT c.icustay_id, min(k.charttime) AS t0 FROM coh c
                   JOIN creat k ON k.hadm_id = c.hadm_id AND k.charttime >= c.intime GROUP BY 1)
        SELECT c.icustay_id, min(k.v) AS baseline_creat
        FROM coh c JOIN f USING (icustay_id)
        JOIN creat k ON k.hadm_id = c.hadm_id AND k.charttime <= f.t0
        GROUP BY 1""")

    build_sofa(con, t)
    build_sepsis3(con, t)


def build_sofa(con: duckdb.DuckDBPyConnection, t) -> None:
    """mimic-code hourly SOFA, with MIMIC-III MetaVision inputs.

    Hour hr covers (e0 + (hr-1) h, e0 + hr h], e0 being the first whole hour at
    or after the first heart rate.  A measurement at time x falls in
    hr = ceil((x - e0) / 1 h), so every component is bucketed arithmetically
    rather than range-joined.
    """
    con.execute("""
        CREATE TABLE hours AS
        WITH times AS (
            SELECT c.icustay_id, c.hadm_id,
                   coalesce(min(ce.charttime), c.intime) AS in_hr,
                   coalesce(max(ce.charttime), c.outtime) AS out_hr
            FROM coh c LEFT JOIN ce ON ce.icustay_id = c.icustay_id AND ce.itemid = 220045
            GROUP BY c.icustay_id, c.hadm_id, c.intime, c.outtime)
        SELECT icustay_id, hadm_id, out_hr,
               CASE WHEN date_trunc('hour', in_hr) = in_hr THEN in_hr
                    ELSE date_trunc('hour', in_hr) + INTERVAL 1 HOUR END AS e0,
               CAST(ceil(date_diff('second', in_hr, out_hr) / 3600.0) AS BIGINT) AS last_hr
        FROM times""")
    con.execute("""
        CREATE TABLE co AS
        SELECT icustay_id, hadm_id, e0, unnest(generate_series(-24, last_hr)) AS hr
        FROM hours""")
    hr = lambda col: f"CAST(ceil(date_diff('second', h.e0, {col}) / 3600.0) AS BIGINT)"  # noqa: E731

    # MAP and GCS, per stay
    con.execute(f"""
        CREATE TABLE c_map AS
        SELECT h.icustay_id, {hr('ce.charttime')} AS hr, min(ce.valuenum) AS meanbp_min
        FROM ce JOIN hours h ON h.icustay_id = ce.icustay_id
        WHERE ce.itemid IN (220052, 220181, 225312) AND ce.valuenum > 0 AND ce.valuenum < 300
        GROUP BY 1, 2""")
    con.execute(f"""
        CREATE TABLE c_gcs AS
        WITH base AS (
            SELECT icustay_id, charttime,
              max(CASE WHEN itemid = 223901 THEN valuenum END) AS motor,
              max(CASE WHEN itemid = 223900 AND val = 'No Response-ETT' THEN 0
                       WHEN itemid = 223900 THEN valuenum END) AS verbal,
              max(CASE WHEN itemid = 220739 THEN valuenum END) AS eyes,
              row_number() OVER (PARTITION BY icustay_id ORDER BY charttime) AS rn
            FROM ce WHERE itemid IN (223900, 223901, 220739) AND icustay_id IS NOT NULL
            GROUP BY icustay_id, charttime),
        g AS (
            SELECT b.icustay_id, b.charttime,
              CASE WHEN b.verbal = 0 THEN 15
                   WHEN b.verbal IS NULL AND p.verbal = 0 THEN 15
                   WHEN p.verbal = 0 THEN coalesce(b.motor, 6) + coalesce(b.verbal, 5) + coalesce(b.eyes, 4)
                   ELSE coalesce(b.motor, coalesce(p.motor, 6)) + coalesce(b.verbal, coalesce(p.verbal, 5))
                      + coalesce(b.eyes, coalesce(p.eyes, 4)) END AS gcs
            FROM base b LEFT JOIN base p
              ON p.icustay_id = b.icustay_id AND b.rn = p.rn + 1
             AND p.charttime > b.charttime - INTERVAL 6 HOUR)
        SELECT h.icustay_id, {hr('g.charttime')} AS hr, min(g.gcs) AS gcs_min
        FROM g JOIN hours h ON h.icustay_id = g.icustay_id
        GROUP BY 1, 2""")

    # Labs, on hadm_id
    con.execute(f"""
        CREATE TABLE c_lab AS
        WITH l AS (
            SELECT hadm_id, charttime, itemid, valuenum FROM {t('LABEVENTS')}
            WHERE itemid IN (50885, 50912, 51265) AND valuenum > 0
              AND hadm_id IN (SELECT hadm_id FROM coh)
              AND NOT (itemid IN (50885, 50912) AND valuenum > 150)
              AND NOT (itemid = 51265 AND valuenum > 10000))
        SELECT h.icustay_id, {hr('l.charttime')} AS hr,
               max(CASE WHEN itemid = 50885 THEN valuenum END) AS bilirubin_max,
               max(CASE WHEN itemid = 50912 THEN valuenum END) AS creatinine_max,
               min(CASE WHEN itemid = 51265 THEN valuenum END) AS platelet_min
        FROM l JOIN hours h ON h.hadm_id = l.hadm_id
        GROUP BY 1, 2""")

    # Arterial blood gases (mimic-code MIMIC-III pivoted_bg + pivoted_bg_art)
    con.execute(f"""
        CREATE TABLE bg AS
        WITH pvt AS (
            SELECT hadm_id, charttime, itemid, "value" AS val,
              CASE WHEN valuenum <= 0 THEN NULL
                   WHEN itemid = 50816 AND (valuenum < 20 OR valuenum > 100) THEN NULL
                   WHEN itemid = 50817 AND valuenum > 100 THEN NULL
                   WHEN itemid = 50815 AND valuenum > 70 THEN NULL
                   WHEN itemid = 50821 AND valuenum > 800 THEN NULL
                   ELSE valuenum END AS vn
            FROM {t('LABEVENTS')}
            WHERE itemid IN (50800, 50801, 50803, 50804, 50811, 50813, 50815, 50816,
                             50817, 50818, 50820, 50821)
              AND hadm_id IN (SELECT hadm_id FROM coh))
        SELECT hadm_id, charttime,
          max(CASE WHEN itemid = 50800 THEN val END) AS specimen,
          avg(CASE WHEN itemid = 50801 THEN vn END) AS aado2,
          avg(CASE WHEN itemid = 50803 THEN vn END) AS bicarbonate,
          avg(CASE WHEN itemid = 50804 THEN vn END) AS totalco2,
          avg(CASE WHEN itemid = 50811 THEN vn END) AS hemoglobin,
          avg(CASE WHEN itemid = 50813 THEN vn END) AS lactate,
          avg(CASE WHEN itemid = 50815 THEN vn END) AS o2flow,
          avg(CASE WHEN itemid = 50816 THEN vn END) AS fio2,
          avg(CASE WHEN itemid = 50817 THEN vn END) AS so2,
          avg(CASE WHEN itemid = 50818 THEN vn END) AS pco2,
          avg(CASE WHEN itemid = 50820 THEN vn END) AS ph,
          avg(CASE WHEN itemid = 50821 THEN vn END) AS po2
        FROM pvt GROUP BY 1, 2
        HAVING sum(CASE WHEN itemid = 50800 THEN 1 ELSE 0 END) < 2""")
    con.execute("""
        CREATE TABLE bg_art AS
        WITH spo2 AS (
            SELECT hadm_id, charttime, avg(valuenum) AS spo2 FROM ce
            WHERE itemid = 220277 AND valuenum > 0 AND valuenum <= 100 GROUP BY 1, 2),
        fio2c AS (
            SELECT hadm_id, charttime,
              max(CASE WHEN valuenum > 0 AND valuenum <= 1 THEN valuenum * 100
                       WHEN valuenum > 1 AND valuenum < 21 THEN NULL
                       WHEN valuenum >= 21 AND valuenum <= 100 THEN valuenum END) AS fio2_chartevents
            FROM ce WHERE itemid = 223835 AND valuenum > 0 AND valuenum < 100 GROUP BY 1, 2),
        s2 AS (
            SELECT b.*, s.spo2,
                   row_number() OVER (PARTITION BY b.hadm_id, b.charttime ORDER BY s.charttime DESC) AS rn
            FROM bg b LEFT JOIN spo2 s ON s.hadm_id = b.hadm_id
             AND s.charttime BETWEEN b.charttime - INTERVAL 2 HOUR AND b.charttime
            WHERE b.po2 IS NOT NULL),
        s3 AS (
            SELECT b.*, f.fio2_chartevents,
                   row_number() OVER (PARTITION BY b.hadm_id, b.charttime ORDER BY f.charttime DESC) AS rn2
            FROM s2 b LEFT JOIN fio2c f ON f.hadm_id = b.hadm_id
             AND f.charttime BETWEEN b.charttime - INTERVAL 4 HOUR AND b.charttime
             AND f.fio2_chartevents > 0
            WHERE b.rn = 1),
        p AS (
            SELECT *, 1 / (1 + exp(-(-0.02544 + 0.04598 * po2
              + coalesce(-0.15356 * spo2, -0.15356 * 97.49420 + 0.13429)
              + coalesce(0.00621 * fio2_chartevents, 0.00621 * 51.49550 + -0.24958)
              + coalesce(0.10559 * hemoglobin, 0.10559 * 10.32307 + 0.05954)
              + coalesce(0.13251 * so2, 0.13251 * 93.66539 + -0.23172)
              + coalesce(-0.01511 * pco2, -0.01511 * 42.08866 + -0.01630)
              + coalesce(0.01480 * fio2, 0.01480 * 63.97836 + -0.31142)
              + coalesce(-0.00200 * aado2, -0.00200 * 442.21186 + -0.01328)
              + coalesce(-0.03220 * bicarbonate, -0.03220 * 22.96894 + -0.06535)
              + coalesce(0.05384 * totalco2, 0.05384 * 24.72632 + -0.01405)
              + coalesce(0.08202 * lactate, 0.08202 * 3.06436 + 0.06038)
              + coalesce(0.10956 * ph, 0.10956 * 7.36233 + -0.00617)
              + coalesce(0.00848 * o2flow, 0.00848 * 7.59362 + -0.35803)))) AS specimen_prob
            FROM s3 WHERE rn2 = 1)
        SELECT hadm_id, charttime, specimen, specimen_prob,
               CASE WHEN coalesce(fio2, fio2_chartevents) IS NOT NULL
                    THEN 100 * po2 / coalesce(fio2, fio2_chartevents) END AS pao2fio2ratio
        FROM p
        WHERE specimen = 'ART' OR (specimen IS NULL AND specimen_prob > 0.75)""")
    con.execute(f"""
        CREATE TABLE c_pf AS
        WITH a AS (
            SELECT h.icustay_id, {hr('b.charttime')} AS hr, b.pao2fio2ratio,
                   bool_or(v.icustay_id IS NOT NULL) AS vented
            FROM bg_art b JOIN hours h ON h.hadm_id = b.hadm_id
            LEFT JOIN vent_episodes v ON v.icustay_id = h.icustay_id
             AND v.status = 'InvasiveVent' AND b.charttime BETWEEN v.starttime AND v.endtime
            GROUP BY h.icustay_id, h.e0, b.charttime, b.pao2fio2ratio)
        SELECT icustay_id, hr,
               min(CASE WHEN NOT vented THEN pao2fio2ratio END) AS pf_novent,
               min(CASE WHEN vented THEN pao2fio2ratio END) AS pf_vent
        FROM a GROUP BY 1, 2""")

    # Urine output over the preceding 24 h (mimic-code urine_output_rate)
    con.execute(f"""
        CREATE TABLE c_uo AS
        WITH uo AS (
            SELECT icustay_id, charttime,
                   sum(CASE WHEN itemid = 227488 AND "value" > 0 THEN -1 * "value" ELSE "value" END) AS urineoutput
            FROM {t('OUTPUTEVENTS')}
            WHERE itemid IN (226559, 226560, 226561, 226584, 226563, 226564, 226565,
                             226567, 226557, 226558, 227488, 227489)
              AND coalesce(CAST(iserror AS VARCHAR), '0') <> '1'
              AND icustay_id IN (SELECT icustay_id FROM coh)
            GROUP BY 1, 2),
        tm AS (
            SELECT uo.icustay_id, uo.charttime, uo.urineoutput, h.e0,
                   date_diff('minute', coalesce(lag(uo.charttime) OVER w,
                                                h.e0 - INTERVAL 1 HOUR), uo.charttime) AS since_last
            FROM uo JOIN hours h USING (icustay_id)
            WINDOW w AS (PARTITION BY uo.icustay_id ORDER BY uo.charttime)),
        r AS (
            SELECT icustay_id, charttime, e0,
              sum(urineoutput) OVER w AS uo_24,
              sum(since_last) OVER w / 60.0 AS tm_24
            FROM tm
            WINDOW w AS (PARTITION BY icustay_id ORDER BY charttime
                         RANGE BETWEEN INTERVAL 23 HOURS PRECEDING AND CURRENT ROW))
        SELECT icustay_id, CAST(ceil(date_diff('second', e0, charttime) / 3600.0) AS BIGINT) AS hr,
               max(CASE WHEN tm_24 >= 22 AND tm_24 <= 30 THEN uo_24 / tm_24 * 24 END) AS uo_24hr
        FROM r GROUP BY 1, 2""")

    # Vasoactive rates, spread over every hour-end they cover
    con.execute(f"""
        CREATE TABLE c_vaso AS
        WITH inf AS (
            SELECT i.icustay_id, i.itemid, i.rate,
                   CAST(floor(date_diff('second', h.e0, i.starttime) / 3600.0) AS BIGINT) + 1 AS hr_from,
                   CAST(floor(date_diff('second', h.e0, i.endtime) / 3600.0) AS BIGINT) AS hr_to
            FROM {t('INPUTEVENTS_MV')} i JOIN hours h ON h.icustay_id = i.icustay_id
            WHERE i.itemid IN (221906, 221289, 221662, 221653) AND i.statusdescription <> 'Rewritten'),
        x AS (SELECT icustay_id, itemid, rate, unnest(generate_series(hr_from, hr_to)) AS hr
              FROM inf WHERE hr_to >= hr_from)
        SELECT icustay_id, hr,
               max(CASE WHEN itemid = 221289 THEN rate END) AS rate_epinephrine,
               max(CASE WHEN itemid = 221906 THEN rate END) AS rate_norepinephrine,
               max(CASE WHEN itemid = 221662 THEN rate END) AS rate_dopamine,
               max(CASE WHEN itemid = 221653 THEN rate END) AS rate_dobutamine
        FROM x GROUP BY 1, 2""")

    con.execute("""
        CREATE TABLE sofa AS
        WITH comp AS (
            SELECT co.icustay_id, co.hr, co.e0 + co.hr * INTERVAL 1 HOUR AS endtime,
                   pf.pf_novent, pf.pf_vent, v.rate_epinephrine, v.rate_norepinephrine,
                   v.rate_dopamine, v.rate_dobutamine, m.meanbp_min, g.gcs_min, u.uo_24hr,
                   l.bilirubin_max, l.creatinine_max, l.platelet_min
            FROM co
            LEFT JOIN c_pf pf USING (icustay_id, hr)
            LEFT JOIN c_vaso v USING (icustay_id, hr)
            LEFT JOIN c_map m USING (icustay_id, hr)
            LEFT JOIN c_gcs g USING (icustay_id, hr)
            LEFT JOIN c_uo u USING (icustay_id, hr)
            LEFT JOIN c_lab l USING (icustay_id, hr)),
        calc AS (
            SELECT *,
              CASE WHEN pf_vent < 100 THEN 4 WHEN pf_vent < 200 THEN 3
                   WHEN pf_novent < 300 THEN 2 WHEN pf_vent < 300 THEN 2
                   WHEN pf_novent < 400 THEN 1 WHEN pf_vent < 400 THEN 1
                   WHEN coalesce(pf_vent, pf_novent) IS NULL THEN NULL ELSE 0 END AS respiration,
              CASE WHEN platelet_min < 20 THEN 4 WHEN platelet_min < 50 THEN 3
                   WHEN platelet_min < 100 THEN 2 WHEN platelet_min < 150 THEN 1
                   WHEN platelet_min IS NULL THEN NULL ELSE 0 END AS coagulation,
              CASE WHEN bilirubin_max >= 12 THEN 4 WHEN bilirubin_max >= 6 THEN 3
                   WHEN bilirubin_max >= 2 THEN 2 WHEN bilirubin_max >= 1.2 THEN 1
                   WHEN bilirubin_max IS NULL THEN NULL ELSE 0 END AS liver,
              CASE WHEN rate_dopamine > 15 OR rate_epinephrine > 0.1 OR rate_norepinephrine > 0.1 THEN 4
                   WHEN rate_dopamine > 5 OR rate_epinephrine <= 0.1 OR rate_norepinephrine <= 0.1 THEN 3
                   WHEN rate_dopamine > 0 OR rate_dobutamine > 0 THEN 2
                   WHEN meanbp_min < 70 THEN 1
                   WHEN coalesce(meanbp_min, rate_dopamine, rate_dobutamine, rate_epinephrine,
                                 rate_norepinephrine) IS NULL THEN NULL ELSE 0 END AS cardiovascular,
              CASE WHEN gcs_min BETWEEN 13 AND 14 THEN 1 WHEN gcs_min BETWEEN 10 AND 12 THEN 2
                   WHEN gcs_min BETWEEN 6 AND 9 THEN 3 WHEN gcs_min < 6 THEN 4
                   WHEN gcs_min IS NULL THEN NULL ELSE 0 END AS cns,
              CASE WHEN creatinine_max >= 5 THEN 4 WHEN uo_24hr < 200 THEN 4
                   WHEN creatinine_max >= 3.5 THEN 3 WHEN uo_24hr < 500 THEN 3
                   WHEN creatinine_max >= 2 THEN 2 WHEN creatinine_max >= 1.2 THEN 1
                   WHEN coalesce(uo_24hr, creatinine_max) IS NULL THEN NULL ELSE 0 END AS renal
            FROM comp)
        SELECT icustay_id, hr, endtime, respiration, coagulation, liver, cardiovascular, cns, renal,
               coalesce(max(respiration) OVER w, 0) + coalesce(max(coagulation) OVER w, 0)
             + coalesce(max(liver) OVER w, 0) + coalesce(max(cardiovascular) OVER w, 0)
             + coalesce(max(cns) OVER w, 0) + coalesce(max(renal) OVER w, 0) AS sofa_24hours
        FROM calc
        WINDOW w AS (PARTITION BY icustay_id ORDER BY hr ROWS BETWEEN 23 PRECEDING AND CURRENT ROW)""")
    con.execute("DELETE FROM sofa WHERE hr < 0")


def build_sepsis3(con: duckdb.DuckDBPyConnection, t) -> None:
    """mimic-code ``suspicion_of_infection`` + ``sepsis3`` on MIMIC-III inputs."""
    con.execute(f"""
        CREATE TABLE abx AS
        SELECT subject_id, hadm_id, icustay_id, itemid, starttime AS antibiotic_time,
               CAST(starttime AS DATE) AS antibiotic_date,
               row_number() OVER (PARTITION BY subject_id ORDER BY starttime, itemid) AS ab_id
        FROM {t('INPUTEVENTS_MV')}
        WHERE ordercategoryname IN ('08-Antibiotics (IV)', '09-Antibiotics (Non IV)')
          AND itemid NOT IN ({ids(NOT_ANTIBACTERIAL)})
          AND statusdescription <> 'Rewritten'
          AND icustay_id IN (SELECT icustay_id FROM coh)""")
    con.execute(f"""
        CREATE TABLE me AS
        SELECT subject_id, CAST(chartdate AS DATE) AS chartdate, charttime,
               row_number() OVER () AS specimen_id
        FROM {t('MICROBIOLOGYEVENTS')}
        WHERE subject_id IN (SELECT subject_id FROM coh)
        GROUP BY subject_id, hadm_id, CAST(chartdate AS DATE), charttime, spec_itemid""")
    con.execute("""
        CREATE TABLE soi AS
        WITH before AS (
            SELECT a.ab_id, a.subject_id,
                   coalesce(m.charttime, CAST(m.chartdate AS TIMESTAMP)) AS t72,
                   row_number() OVER (PARTITION BY a.subject_id, a.ab_id
                                      ORDER BY m.chartdate, m.charttime, m.specimen_id) AS seq
            FROM abx a JOIN me m ON m.subject_id = a.subject_id AND (
                 (m.charttime IS NOT NULL AND a.antibiotic_time > m.charttime
                  AND a.antibiotic_time <= m.charttime + INTERVAL 72 HOUR)
              OR (m.charttime IS NULL AND a.antibiotic_date >= m.chartdate
                  AND a.antibiotic_date <= m.chartdate + INTERVAL 3 DAY))),
        after AS (
            SELECT a.ab_id, a.subject_id,
                   coalesce(m.charttime, CAST(m.chartdate AS TIMESTAMP)) AS t24,
                   row_number() OVER (PARTITION BY a.subject_id, a.ab_id
                                      ORDER BY m.chartdate, m.charttime, m.specimen_id) AS seq
            FROM abx a JOIN me m ON m.subject_id = a.subject_id AND (
                 (m.charttime IS NOT NULL AND a.antibiotic_time >= m.charttime - INTERVAL 24 HOUR
                  AND a.antibiotic_time < m.charttime)
              OR (m.charttime IS NULL AND a.antibiotic_date >= m.chartdate - INTERVAL 1 DAY
                  AND a.antibiotic_date <= m.chartdate)))
        SELECT a.icustay_id, a.ab_id, a.antibiotic_time,
               coalesce(b.t72, f.t24) AS culture_time,
               coalesce(b.t72, a.antibiotic_time) AS suspected_infection_time
        FROM abx a
        LEFT JOIN before b ON b.subject_id = a.subject_id AND b.ab_id = a.ab_id AND b.seq = 1
        LEFT JOIN after f ON f.subject_id = a.subject_id AND f.ab_id = a.ab_id AND f.seq = 1
        WHERE b.t72 IS NOT NULL OR f.t24 IS NOT NULL""")
    con.execute("""
        CREATE TABLE sepsis3 AS
        WITH s1 AS (
            SELECT soi.icustay_id, soi.suspected_infection_time, soi.antibiotic_time,
                   soi.culture_time, s.endtime AS sofa_time, s.sofa_24hours,
                   row_number() OVER (PARTITION BY soi.icustay_id
                                      ORDER BY soi.suspected_infection_time, soi.antibiotic_time,
                                               soi.culture_time, s.endtime) AS rn
            FROM soi JOIN sofa s ON s.icustay_id = soi.icustay_id
             AND s.sofa_24hours >= 2
             AND s.endtime >= soi.suspected_infection_time - INTERVAL 48 HOUR
             AND s.endtime <= soi.suspected_infection_time + INTERVAL 24 HOUR)
        SELECT icustay_id, suspected_infection_time, sofa_time, sofa_24hours,
               greatest(suspected_infection_time, sofa_time) AS sepsis_time
        FROM s1 WHERE rn = 1""")
    con.execute("INSERT INTO onset SELECT icustay_id, 'sepsis', sepsis_time FROM sepsis3")


def stay_frame(con: duckdb.DuckDBPyConnection, pq: Path) -> pd.DataFrame:
    h = lambda ts: f"date_diff('second', c.intime, {ts}) / 3600.0"  # noqa: E731
    return con.execute(f"""
        SELECT c.icustay_id, c.subject_id, c.hadm_id, c.split, c.intime, c.los_h,
               {h('a.deathtime')} AS death_h,
               {h('ov.ts')} AS vent_h, {h('op.ts')} AS vaso_h,
               {h('os.ts')} AS sepsis_h, {h('ok.ts')} AS aki_h,
               b.baseline_creat
        FROM coh c
        JOIN read_parquet('{pq / 'ADMISSIONS.parquet'}') a ON a.hadm_id = c.hadm_id
        LEFT JOIN onset ov ON ov.icustay_id = c.icustay_id AND ov.task = 'vent'
        LEFT JOIN onset op ON op.icustay_id = c.icustay_id AND op.task = 'vaso'
        LEFT JOIN onset os ON os.icustay_id = c.icustay_id AND os.task = 'sepsis'
        LEFT JOIN onset ok ON ok.icustay_id = c.icustay_id AND ok.task = 'aki'
        LEFT JOIN baseline b ON b.icustay_id = c.icustay_id
        ORDER BY c.icustay_id""").df()


def grid_counts(stay, onset_h: float, horizon: int, is_death: bool) -> tuple[bool, int, int]:
    """(already had it at T0, grid rows, positive rows) for one stay.

    Rows are t = T0, T0+1, ... <= min(LOS, death).  Onset tasks keep rows with
    t < onset; a row is positive when the event is in (t, t+H].
    """
    end = stay.los_h if pd.isna(stay.death_h) else min(stay.los_h, stay.death_h)
    t_max = math.floor(end + 1e-9)
    if is_death:
        if not pd.isna(stay.death_h) and stay.death_h <= T0_H:
            return True, 0, 0
        rows = max(0, t_max - T0_H + 1)
        if pd.isna(stay.death_h):
            return False, rows, 0
        lo, hi = max(T0_H, math.ceil(stay.death_h - horizon)), min(t_max, math.ceil(stay.death_h) - 1)
        return False, rows, max(0, hi - lo + 1)
    if pd.isna(onset_h):
        return False, max(0, t_max - T0_H + 1), 0
    if onset_h <= T0_H:
        return True, 0, 0
    t_max = min(t_max, math.ceil(onset_h) - 1)
    rows = max(0, t_max - T0_H + 1)
    lo = max(T0_H, math.ceil(onset_h - horizon))
    return False, rows, max(0, t_max - lo + 1)


def summarise(stays: pd.DataFrame) -> pd.DataFrame:
    out = []
    for task, (col, horizon) in TASKS.items():
        frame = stays
        if task.startswith("aki"):
            frame = stays[stays.baseline_creat.isna() | (stays.baseline_creat <= 4)]
        rec = pd.DataFrame(
            [(s.split, s.subject_id, *grid_counts(s, getattr(s, col), horizon, task.startswith("death")))
             for s in frame.itertuples()],
            columns=["split", "subject_id", "already", "rows", "pos"])
        already = int(rec.already.sum())
        rec = rec[~rec.already & (rec.rows > 0)]
        for split, g in [("all", rec)] + [(k, rec[rec.split == k]) for k in ("train", "val", "test")]:
            out.append({
                "task": task, "horizon_h": horizon, "split": split,
                "stays": len(g), "patients": g.subject_id.nunique(),
                "stays_ever_positive": int((g.pos > 0).sum()),
                "stay_prevalence_pct": round(100 * (g.pos > 0).mean(), 1),
                "patient_hours": int(g.rows.sum()), "positive_hours": int(g.pos.sum()),
                "hour_prevalence_pct": round(100 * g.pos.sum() / max(1, g.rows.sum()), 2),
                "excluded_already_at_4h": already if split == "all" else None,
            })
    return pd.DataFrame(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--parquet", type=Path, default=Path(MIMIC3_PARQUET_DIR))
    parser.add_argument("--out", type=Path, default=EWS / "cohort" / "panel_onsets.parquet")
    parser.add_argument("--counts", type=Path, default=EWS / "results" / "panel_label_counts.csv")
    args = parser.parse_args()

    con = duckdb.connect()
    con.execute("PRAGMA threads=4")
    con.execute("PRAGMA memory_limit='8GB'")
    build(con, args.parquet)

    stays = stay_frame(con, args.parquet)
    stays.to_parquet(args.out, index=False)
    con.execute(f"COPY sofa TO '{args.out.with_name('panel_sofa_hourly.parquet')}' (FORMAT PARQUET)")
    counts = summarise(stays)
    counts.to_csv(args.counts, index=False)

    pd.set_option("display.width", 250)
    print(f"cohort: {len(stays):,} stays / {stays.subject_id.nunique():,} patients")
    print(stays.groupby("split").agg(stays=("icustay_id", "size"),
                                     patients=("subject_id", "nunique")).to_string())
    print("\nonset found anywhere in stay:",
          {c: int(stays[c].notna().sum()) for c in ("vent_h", "vaso_h", "sepsis_h", "aki_h", "death_h")})
    audit = con.execute("""
        SELECT count(DISTINCT icustay_id) AS sofa_stays,
               round(avg(sofa_24hours), 2) AS mean_sofa,
               round(100 * avg(CASE WHEN respiration IS NOT NULL THEN 1 ELSE 0 END), 1) AS pct_hours_resp,
               round(100 * avg(CASE WHEN cardiovascular IS NOT NULL THEN 1 ELSE 0 END), 1) AS pct_hours_cv
        FROM sofa""").df()
    print("sofa audit:", audit.to_dict("records")[0])
    print("suspected infection stays:",
          con.execute("SELECT count(DISTINCT icustay_id) FROM soi").fetchone()[0],
          "| sepsis-3 stays:", con.execute("SELECT count(*) FROM sepsis3").fetchone()[0],
          "| baseline creatinine > 4:", int((stays.baseline_creat > 4).sum()))
    print("\n" + counts.to_string(index=False))
    print(f"\nwrote {args.out}\nwrote {args.counts}")


if __name__ == "__main__":
    main()
