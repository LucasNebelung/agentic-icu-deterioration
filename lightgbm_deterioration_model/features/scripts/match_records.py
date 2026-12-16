"""Match every monitor numerics record to the MetaVision ICU stay it starts in. No network.

Usage: match_records.py [--check-against cohort/matched_records_fiddle.parquet]

Writes cohort/matched_records.parquet: one row per (record, stay) where the record's start
falls in [intime - 6 h, outtime). The start comes from the record name
(pSSSSSS-YYYY-MM-DD-hh-mm), so this needs only the local RECORDS-numerics index.

Cohort (2026-09-25): every MetaVision ICU stay - FIDDLE's population files are no
longer the root. MetaVision is kept on its own grounds: only MetaVision records infusions
with start times and rates (INPUTEVENTS_MV) and bedside procedures (PROCEDUREEVENTS_MV).
The file this replaces was the same match restricted to FIDDLE's 21,769 stays; FIDDLE also
dropped stays with ventilation and a vasopressor both started before 4 h unless alive and
still in the ICU at 48 h, which removed mostly early post-cardiac-surgery patients.

--check-against: the old file must be reproduced exactly on the stays it covers.
"""
import argparse
from pathlib import Path

import pandas as pd
import os

COHORT = Path(__file__).resolve().parent.parent / "cohort"
PARQ = Path(os.environ.get("MIMIC3_PARQUET_DIR") or "~/!Developing_Code/Datasets/mimic-iii_parquet").expanduser()
PRE_ADMISSION_H = 6          # a monitor started in the ED or during transfer still counts

ap = argparse.ArgumentParser()
ap.add_argument("--check-against", type=Path)
ap.add_argument("--out", type=Path, default=COHORT / "matched_records.parquet")
a = ap.parse_args()

recs = pd.DataFrame({"record": [l.strip() for l in open(COHORT / "RECORDS-numerics") if l.strip()]})
name = recs.record.str.rsplit("/", n=1).str[-1]
recs["subject_id"] = name.str[1:7].astype(int)
recs["start"] = pd.to_datetime(name.str[8:24], format="%Y-%m-%d-%H-%M")

stays = pd.read_parquet(PARQ / "ICUSTAYS.parquet")
stays.columns = stays.columns.str.lower()
stays = stays[stays.dbsource == "metavision"][
    ["subject_id", "icustay_id", "intime", "outtime", "los", "dbsource", "first_careunit"]]

m = recs.merge(stays, on="subject_id")
m = m[(m.start >= m.intime - pd.Timedelta(hours=PRE_ADMISSION_H)) & (m.start < m.outtime)].copy()
m["start_vs_intime_h"] = (m.start - m.intime).dt.total_seconds() / 3600
m["los_h"] = (m.outtime - m.intime).dt.total_seconds() / 3600
m["starts_in_stay"] = True
m = m[["subject_id", "start", "record", "icustay_id", "intime", "outtime", "los", "dbsource",
       "first_careunit", "start_vs_intime_h", "los_h", "starts_in_stay"]]
m = m.sort_values(["icustay_id", "start", "record"]).reset_index(drop=True)
print(f"{len(m):,} (record, stay) rows; {m.icustay_id.nunique():,} stays / "
      f"{m.subject_id.nunique():,} patients")

if a.check_against:
    old = pd.read_parquet(a.check_against)
    mine = m[m.icustay_id.isin(set(old.icustay_id))]
    key = ["icustay_id", "record"]
    old_s = old.sort_values(key).reset_index(drop=True)
    mine_s = mine.sort_values(key).reset_index(drop=True)[old_s.columns]
    same = len(old_s) == len(mine_s) and all(
        (old_s[c].astype(str) == mine_s[c].astype(str)).all() for c in old_s.columns)
    print(f"check against {a.check_against.name}: {len(old_s):,} old rows, {len(mine_s):,} rebuilt "
          f"on the same stays -> {'IDENTICAL' if same else 'DIFFERENT'}")
    if not same:
        raise SystemExit("rebuild does not reproduce the old match - not writing")

m.to_parquet(a.out, index=False)
print("wrote", a.out)
