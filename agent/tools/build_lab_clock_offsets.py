"""Put LABEVENTS on the MetaVision clock, admission by admission.

    python tools/build_lab_clock_offsets.py

The procedure the MIMIC maintainers recommend (MIT-LCP/mimic-code issue #784, Alistair
Johnson, 2020/2023): for a subset of MetaVision admissions - those charted in summer -
LABEVENTS runs one hour *behind* the charted data, a bug not fixed in MIMIC-III. Detect
the affected ``hadm_id`` by matching lab values against their copies in CHARTEVENTS,
then add one hour to *all* their LABEVENTS rows.

Here: ten analytes MetaVision copies (potassium, creatinine, haemoglobin, sodium,
glucose, WBC, platelets, BUN, lactate, arterial pH), same value and either the same
charttime ("in step") or the copy exactly 60 minutes after the lab ("behind"). An
admission is shifted when "behind" outnumbers "in step". One deviation, on the safe
side: a MetaVision admission with no matched value at all is shifted too - the later
reading can only make a result appear later, never earlier.

Measured 2026-10-14/15 on the whole MetaVision population: 1.23 million pairs, 65 % behind,
69 the other way. Cultures and radiology, timed against MetaVision's own "Blood Cultured"
and "Chest X-Ray" events, show no seasonal step - LABEVENTS is the odd clock. 482
admissions change state during the stay (the shifted calendar's DST date); per the
procedure they take their majority, so the rest of their labs stays an hour off.

Writes ``src/raw/lab_clock_offsets.parquet`` (per ICU stay; ``raw/`` is not tracked):
icustay_id, hadm_id, from_min (NaN: the whole stay), offset_min, in_step, behind, basis.
Read by ``mimic_availability.lab_clock_shift``, in the agent's ``Labs`` and in the
physician console alike.
"""

from __future__ import annotations

import os
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT / "src" / "raw" / "lab_clock_offsets.parquet"
P = Path(os.environ.get("MIMIC3_PARQUET_DIR",
                        Path.home() / "!Developing_Code/Datasets/mimic-iii_parquet"))
#: MetaVision lab copy -> LABEVENTS itemid: potassium, creatinine, haemoglobin, sodium,
#: glucose, WBC, platelets, BUN, lactate, arterial pH.
PAIRS = {227442: 50971, 220615: 50912, 220228: 51222, 220645: 50983, 220621: 50931,
         220546: 51301, 227457: 51265, 225624: 51006, 225668: 50813, 223830: 50820}
def main() -> None:
    con = duckdb.connect()
    con.execute("SET memory_limit='8GB'")
    con.register("pairs", pd.DataFrame({"mv": list(PAIRS), "lab": list(PAIRS.values())}))
    con.execute(f"""CREATE TABLE st AS SELECT icustay_id, hadm_id, intime FROM '{P}/ICUSTAYS.parquet'
                    WHERE dbsource = 'metavision'""")
    con.execute(f"""CREATE TABLE mv AS SELECT c.icustay_id, c.hadm_id, c.itemid, c.charttime, c.valuenum
        FROM '{P}/CHARTEVENTS.parquet' c WHERE c.itemid IN (SELECT mv FROM pairs)
        AND c.valuenum IS NOT NULL AND c.icustay_id IN (SELECT icustay_id FROM st)""")
    con.execute(f"""CREATE TABLE lab AS SELECT l.hadm_id, l.itemid, l.charttime, l.valuenum
        FROM '{P}/LABEVENTS.parquet' l WHERE l.itemid IN (SELECT lab FROM pairs)
        AND l.valuenum IS NOT NULL AND l.hadm_id IN (SELECT hadm_id FROM st)""")
    h = con.execute("""SELECT mv.hadm_id,
            count(*) FILTER (WHERE lab.charttime = mv.charttime) AS in_step,
            count(*) FILTER (WHERE lab.charttime + INTERVAL 60 MINUTE = mv.charttime) AS behind,
            count(*) FILTER (WHERE lab.charttime - INTERVAL 60 MINUTE = mv.charttime) AS ahead
        FROM mv JOIN pairs ON mv.itemid = pairs.mv
        JOIN lab ON lab.hadm_id = mv.hadm_id AND lab.itemid = pairs.lab AND lab.valuenum = mv.valuenum
         AND lab.charttime IN (mv.charttime, mv.charttime - INTERVAL 60 MINUTE, mv.charttime + INTERVAL 60 MINUTE)
        GROUP BY 1""").df()
    print(f"{len(h):,} admissions matched: {int(h.in_step.sum()):,} values in step, "
          f"{int(h.behind.sum()):,} lab 60 min behind, {int(h.ahead.sum()):,} ahead")
    stays = con.execute("SELECT icustay_id, hadm_id FROM st").df().merge(h, on="hadm_id", how="left")
    matched = stays.in_step.notna()
    stays["offset_min"] = np.where(~matched | (stays.behind > stays.in_step), 60, 0)
    stays["basis"] = np.where(~matched, "no match: the later reading",
                              np.where(stays.behind > stays.in_step, "lab behind", "in step"))
    stays["from_min"] = np.nan
    out = stays[["icustay_id", "hadm_id", "from_min", "offset_min", "in_step", "behind", "basis"]]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT, index=False)
    both = h[(h.in_step > 0) & (h.behind > 0)]
    print(f"wrote {OUT.relative_to(PROJECT)}: {len(out):,} MetaVision stays - "
          + ", ".join(f"{k} {v}" for k, v in out.basis.value_counts().items()))
    print(f"admissions with values both in step and behind (state changes in the stay): {len(both)}")


if __name__ == "__main__":
    main()
