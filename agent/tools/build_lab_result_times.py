"""When each laboratory result reached the ICU chart, where MIMIC-III recorded it.

    python tools/build_lab_result_times.py

LABEVENTS has no result time. But MetaVision receives laboratory results through an
interface and writes each one into CHARTEVENTS (``D_ITEMS`` category ``Labs``) as a row of
its own, with a ``charttime`` (the draw, on the ICU's clock) and a ``storetime`` (when
the value arrived in the chart). For a result that has such a copy, that storetime is
the moment the ICU team could read it - a real result time, row by row. On the test
patients 78 % of the results drawn during the ICU stay have one (potassium, sodium,
creatinine, haemoglobin, blood gases: 92-99 %); results from before the ICU almost never
do (3 %), nor do rarer analytes or CareVue stays. Those keep the rule: draw plus the
MIMIC-IV median turnaround (``mimic_availability``).

How a LABEVENTS row finds its copy:

1. Which MetaVision item copies which laboratory item is learnt from the data: pairs with
   the same stay and value, the copy at the same charttime or exactly 60 minutes later
   (LABEVENTS runs an hour behind in summer, ``build_lab_clock_offsets.py``). A laboratory
   item maps to the MetaVision item that holds >= 90 % of its pairs (and >= 100 of them).
2. Each LABEVENTS row is matched to a copy of its mapped item with the same value at
   0 or +60 minutes. Where both exist (the same value an hour apart), the admission's
   clock offset decides. Several saves of the copy: the first one.
3. The row gets ``shift_min`` (0 or 60 - its own clock offset, so a copy also corrects
   an admission that changed state mid-stay) and ``delay_min`` = the copy's storetime
   minus its charttime, never below 0.

Writes ``src/raw/lab_result_times.parquet`` (per lab row and stay; ``raw/`` is not
tracked), sorted by icustay_id so a reader loads one stay. Read by
``mimic_availability.lab_result_times``, in the agent's ``Labs`` and the physician console.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import duckdb
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT / "src" / "raw" / "lab_result_times.parquet"
OFFSETS = PROJECT / "src" / "raw" / "lab_clock_offsets.parquet"
DELAYS = PROJECT / "src" / "availability_delays.json"
P = Path(os.environ.get("MIMIC3_PARQUET_DIR",
                        Path.home() / "!Developing_Code/Datasets/mimic-iii_parquet"))
MIN_PAIRS, MIN_SHARE = 100, 0.9


def main() -> None:
    con = duckdb.connect()
    con.execute("SET memory_limit='10GB'")
    con.execute("PRAGMA threads=6")
    con.execute(f"""CREATE TABLE st AS SELECT icustay_id, hadm_id, intime, outtime
        FROM '{P}/ICUSTAYS.parquet' WHERE dbsource = 'metavision'""")
    con.register("off", pd.read_parquet(OFFSETS)[["icustay_id", "offset_min"]])
    # every LABEVENTS row a stay's reader can see: the day before the unit and the stay
    con.execute(f"""CREATE TABLE lab AS SELECT st.icustay_id, l.row_id, l.itemid, l.charttime, l.valuenum
        FROM '{P}/LABEVENTS.parquet' l JOIN st ON l.hadm_id = st.hadm_id
        WHERE l.valuenum IS NOT NULL
          AND l.charttime BETWEEN st.intime - INTERVAL 24 HOUR AND st.outtime""")
    con.execute(f"""CREATE TABLE mv AS SELECT c.icustay_id, c.itemid, c.charttime, c.storetime, c.valuenum
        FROM '{P}/CHARTEVENTS.parquet' c
        WHERE c.itemid IN (SELECT itemid FROM '{P}/D_ITEMS.parquet' WHERE category = 'Labs')
          AND c.valuenum IS NOT NULL AND coalesce(c.error, 0) = 0
          AND c.icustay_id IN (SELECT icustay_id FROM st)""")
    print("rows:", con.sql("SELECT (SELECT count(*) FROM lab), (SELECT count(*) FROM mv)").fetchone())

    # 1 - which MetaVision item copies which laboratory item
    con.execute("""CREATE TABLE cand AS SELECT lab.row_id, lab.icustay_id, lab.itemid AS lab_item,
            mv.itemid AS mv_item, date_diff('minute', lab.charttime, mv.charttime) AS d,
            mv.charttime AS mv_t, mv.storetime AS mv_s
        FROM lab JOIN mv ON mv.icustay_id = lab.icustay_id AND mv.valuenum = lab.valuenum
         AND mv.charttime IN (lab.charttime, lab.charttime + INTERVAL 60 MINUTE)""")
    pairs = con.sql("SELECT lab_item, mv_item, count(*) n FROM cand GROUP BY 1, 2").df()
    total = pairs.groupby("lab_item").n.transform("sum")
    pairs["share"] = pairs.n / total
    mapping = pairs[(pairs.n >= MIN_PAIRS) & (pairs.share >= MIN_SHARE)][["lab_item", "mv_item"]]
    print(f"item map: {len(mapping)} laboratory items -> their MetaVision copy")
    con.register("map", mapping)

    # 2 - each row's copy: mapped item, same value, 0 or +60 min; the admission decides ties
    rows = con.execute("""WITH m AS (
            SELECT cand.*, (cand.d = off.offset_min) AS fits
            FROM cand JOIN map ON map.lab_item = cand.lab_item AND map.mv_item = cand.mv_item
            JOIN off USING (icustay_id)),
          pick AS (SELECT row_id, icustay_id,
              arg_max(d, fits::INT * 1000 - d) AS shift_min FROM m GROUP BY 1, 2)
        SELECT pick.icustay_id, pick.row_id, pick.shift_min,
               greatest(0, date_diff('second', min(m.mv_t), min(m.mv_s)) / 60.0) AS delay_min
        FROM pick JOIN m ON m.row_id = pick.row_id AND m.icustay_id = pick.icustay_id AND m.d = pick.shift_min
        GROUP BY 1, 2, 3 ORDER BY 1, 2""").df()
    rows["shift_min"] = rows.shift_min.astype("int16")
    rows["delay_min"] = rows.delay_min.astype("float32")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    rows.to_parquet(OUT, index=False, row_group_size=200_000)

    n_lab = con.sql("SELECT count(*) FROM lab").fetchone()[0]
    print(f"wrote {OUT.relative_to(PROJECT)}: {len(rows):,} of {n_lab:,} lab rows have a real result "
          f"time ({len(rows) / n_lab:.1%}), {rows.icustay_id.nunique():,} stays")
    print("delay_min p10/p50/p90:", rows.delay_min.quantile([.1, .5, .9]).round(0).tolist(),
          "| shift 60:", f"{(rows.shift_min == 60).mean():.1%}")
    # sanity: the copies' delays against the MIMIC-IV medians the rule uses
    delays = json.loads(DELAYS.read_text())["lab_itemid"]
    con.register("r", rows)
    check = con.sql("""SELECT lab.itemid, count(*) n, median(r.delay_min) med FROM r
        JOIN lab ON lab.row_id = r.row_id AND lab.icustay_id = r.icustay_id GROUP BY 1
        ORDER BY n DESC LIMIT 12""").df()
    check["mimic_iv_p50"] = [delays.get(str(i), {}).get("p50") for i in check.itemid]
    print(check.to_string(index=False))


if __name__ == "__main__":
    main()
