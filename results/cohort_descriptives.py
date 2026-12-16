#!/usr/bin/env python
"""Cohort numbers quoted in thesis section 3.2.1: deaths along the inclusion funnel and data volume per stay-day.

    python results/cohort_descriptives.py

Aggregates only; nothing patient-level is written. Reads the MIMIC-III parquet tree, the monitor cohort
(panel_onsets.parquet, 6,452 stays), the clock screen (3,962 patients) and the eligible pool (3,728 patients).
"ICU death" = death at or before ICU discharge (death_h <= los_h), as in the pool's D_/S_ cells.
Records count rows timestamped within [ICU admission, ICU discharge]; monitored minutes come from the coverage
tables the LightGBM features and the Oracle's window rule read (work_full + work_add).
"""
from pathlib import Path

import duckdb
import pandas as pd

PARQUET = Path.home() / "!Developing_Code/Datasets/mimic-iii_parquet"
ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "lightgbm_deterioration_model/features"

con = duckdb.connect()
con.execute("SET memory_limit='7GB'")
for name in ("PATIENTS", "ADMISSIONS", "ICUSTAYS"):
    con.execute(f"CREATE VIEW {name} AS SELECT * FROM '{PARQUET / (name + '.parquet')}'")
con.execute(f"CREATE VIEW NOTE AS SELECT hadm_id, trim(category) AS cat FROM '{PARQUET / 'NOTEEVENTS.parquet'}'")
onsets = pd.read_parquet(FEATURES / "cohort/panel_onsets.parquet")
screen = pd.read_parquet(ROOT / "oracle/runs/pool_clock_screen_v7.parquet")
pool = pd.read_parquet(ROOT / "oracle/runs/pool_eligible_v7.parquet")
con.register("onsets", onsets)
con.register("pool", pool[["icustay_id", "split"]])


def line(label, d):
    print(f"{label:40s} n = {len(d):5d}   ICU death {int(d.icu_death.sum()):4d} ({d.icu_death.mean():5.1%})"
          f"   hospital death {int(d.hosp.sum()):4d} ({d.hosp.mean():5.1%})")


# --- reference: all MetaVision stays ---------------------------------------------------------------------------
mv = con.execute("""
    SELECT (a.deathtime IS NOT NULL AND a.deathtime <= s.outtime) AS icu_death, a.hospital_expire_flag AS hosp
    FROM ICUSTAYS s JOIN ADMISSIONS a USING (hadm_id) WHERE s.dbsource = 'metavision'""").df()
print("Deaths along the inclusion funnel (stays; removed rows indented)")
line("all MetaVision stays", mv)

# --- funnel from the monitor cohort -----------------------------------------------------------------------------
df = con.execute("""
    SELECT o.icustay_id, o.subject_id, o.los_h, (o.death_h IS NOT NULL AND o.death_h <= o.los_h) AS icu_death,
           a.hospital_expire_flag AS hosp, date_diff('day', p.dob, s.intime) / 365.2425 AS age,
           (SELECT count(*) FROM ICUSTAYS s2 WHERE s2.hadm_id = o.hadm_id) AS stays_in_admission,
           (SELECT count(*) FROM NOTE n WHERE n.hadm_id = o.hadm_id AND n.cat = 'Discharge summary') AS ds
    FROM onsets o JOIN ICUSTAYS s USING (icustay_id) JOIN ADMISSIONS a ON a.hadm_id = o.hadm_id
    JOIN PATIENTS p ON p.subject_id = o.subject_id""").df()
line("monitor cohort", df)
line("  removed: stay > 120 h", df[df.los_h > 120])
d = df[df.los_h <= 120]
line("stay <= 120 h", d)
line("  removed: not the only ICU stay", d[d.stays_in_admission > 1])
d = d[d.stays_in_admission == 1]
line("  removed: age outside 18-89", d[~d.age.between(18, 89)])
d = d[d.age.between(18, 89)]
line("  removed: no discharge summary", d[d.ds == 0])
d = d[d.ds >= 1]
line("one ICU stay of its admission, 18-89, DS", d)
scr = df[df.icustay_id.isin(screen.icustay_id)]
line("one stay per patient (clock-screened)", scr)
gone = scr[~scr.icustay_id.isin(pool.icustay_id)]
line("  removed: clock screen / < 5 windows", gone)
fewer = screen[screen.verdict.eq("pass") & ~screen.icustay_id.isin(pool.icustay_id)]
line("    of these: < 5 monitored windows", scr[scr.icustay_id.isin(fewer.icustay_id)])
elig = df[df.icustay_id.isin(pool.icustay_id)].merge(pool[["icustay_id", "split"]], on="icustay_id")
line("eligible pool", elig)
for split, g in elig.groupby("split"):
    line(f"  {split}", g)

# --- data volume per stay-day -----------------------------------------------------------------------------------
con.execute("CREATE TABLE st AS SELECT icustay_id, hadm_id, intime, outtime FROM ICUSTAYS "
            "WHERE icustay_id IN (SELECT icustay_id FROM pool)")
vol = pool[["icustay_id", "los_h"]].set_index("icustay_id")
SOURCES = {  # table: (join key, time column, extra filter)
    "CHARTEVENTS": ("icustay_id", "charttime", "AND coalesce(t.error, 0) = 0"),
    "LABEVENTS": ("hadm_id", "charttime", ""),
    "INPUTEVENTS_MV": ("icustay_id", "starttime", ""),
    "OUTPUTEVENTS": ("icustay_id", "charttime", ""),
    "PROCEDUREEVENTS_MV": ("icustay_id", "starttime", ""),
    "MICROBIOLOGYEVENTS": ("hadm_id", "charttime", ""),
    "NOTEEVENTS": ("hadm_id", "charttime", ""),
}
for table, (key, tcol, extra) in SOURCES.items():
    n = con.execute(f"""SELECT st.icustay_id, count(*) AS n FROM '{PARQUET / (table + '.parquet')}' t
                        JOIN st ON t.{key} = st.{key}
                        WHERE t.{tcol} BETWEEN st.intime AND st.outtime {extra} GROUP BY 1""").df()
    vol[table] = n.set_index("icustay_id").n.reindex(vol.index).fillna(0)
vol["records"] = vol[list(SOURCES)].sum(axis=1)
cov = pd.concat([pd.read_parquet(FEATURES / d / "monitor_windows.parquet") for d in ("work_full", "work_add")])
cov = cov[cov.icustay_id.isin(vol.index)].merge(vol[["los_h"]], left_on="icustay_id", right_index=True)
cov = cov[(cov.end_min > 0) & (cov.end_min <= cov.los_h * 60)]
vol["monitored_minutes"] = cov.groupby("icustay_id").monitored_min.sum().reindex(vol.index).fillna(0)


def iqr(s):
    return f"median {s.median():7,.0f}  [IQR {s.quantile(.25):,.0f}-{s.quantile(.75):,.0f}]"


print(f"\nData volume, {len(vol):,} eligible stays, within ICU admission and discharge")
days = vol.los_h / 24
for col in list(SOURCES) + ["records", "monitored_minutes"]:
    print(f"{col:20s} per stay-day {iqr(vol[col] / days)}   per stay {iqr(vol[col])}")
print(f"{'stay length (h)':20s} {iqr(vol.los_h)}")
