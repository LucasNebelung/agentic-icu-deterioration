"""Real exposure (2026-12-01) of the console's derived blood-gas specimen (icu_gold.lab_display) on the 712 v6 test windows.

The console votes each draw's specimen from all ICU-chart copies of the stay (no storetime cut) and from all
results of the draw. Time-locked, the vote may use only copies stored by the window end and results readable
by then. A window is exposed if a specimen row readable at its end names something else than the time-locked
vote would (including a name where the time-locked vote has none).
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "oracle" / "src"), str(ROOT / "agent" / "src")]
from icu_gold import lab_display as ld  # noqa: E402
from icu_gold.grouping import layout_for  # noqa: E402
import mimic_availability as av  # noqa: E402
import os

P = (os.environ.get("MIMIC3_PARQUET_DIR") or os.path.expanduser("~/!Developing_Code/Datasets/mimic-iii_parquet"))
con = duckdb.connect()

wins = defaultdict(set)
hadm = {}
for run in ("v6_test_w01", "v6_test_w02", "v6_test_w03"):
    for p in json.loads((ROOT / "oracle" / "runs" / run / "manifest.json").read_text())["patients"]:
        wins[int(p["icustay_id"])].update(float(e) for e in p["window_ends_min"])
        hadm[int(p["icustay_id"])] = int(p["hadm_id"])

items = con.execute(f"SELECT itemid, label, fluid FROM '{P}/D_LABITEMS.parquet'").fetchall()
gas_items = {}
for itemid, label, fluid in items:
    name = f"{label} ({fluid})"
    if (layout_for("lab", name) or {}).get("p") == "gas":
        gas_items[int(itemid)] = name

copy_ids = ",".join(map(str, ld.CHART_COPIES))
n_win = n_exp = 0
kinds = Counter()
draws_exposed = 0
per_stay = Counter()
for stay in sorted(wins):
    intime_sql = f"(SELECT intime FROM '{P}/ICUSTAYS.parquet' WHERE icustay_id = {stay})"
    labs = con.execute(f"""
        SELECT l.row_id, l.itemid, date_diff('second', {intime_sql}, l.charttime) / 60.0, l.valuenum, l.value
        FROM '{P}/LABEVENTS.parquet' l
        WHERE l.hadm_id = {hadm[stay]} AND l.itemid IN ({",".join(map(str, gas_items))})""").fetchall()
    copies = con.execute(f"""
        SELECT c.itemid, date_diff('second', {intime_sql}, c.charttime) / 60.0,
               date_diff('second', {intime_sql}, c.storetime) / 60.0, c.valuenum
        FROM '{P}/CHARTEVENTS.parquet' c
        WHERE c.icustay_id = {stay} AND c.itemid IN ({copy_ids})
          AND c.valuenum IS NOT NULL AND coalesce(c.error, 0) = 0""").fetchall()
    real = av.lab_result_times(stay)
    shifts = av.lab_clock_shift(stay, [m for _, _, m, _, _ in labs])
    recs = []
    for (row_id, itemid, minute, valuenum, value), shift in zip(labs, shifts):
        name = gas_items[int(itemid)]
        own = real.get(int(row_id))
        if own:
            shift, delay = own
        else:
            delay = float(av.lab_delay_by_name(name))
        t = minute + shift
        recs.append({"t": t, "a": t + delay, "name": name,
                     "value": valuenum if valuenum is not None else value})
    draws = defaultdict(list)
    for r in recs:
        draws[round(r["t"])].append(r)

    def copies_by(cut):
        out = defaultdict(set)
        for item, cm, sm, v in copies:
            if cut is None or (sm is not None and sm <= cut):
                out[(round(cm), round(float(v), 3))].add(ld.CHART_COPIES[int(item)])
        return out

    all_copies = copies_by(None)
    for tw in sorted(wins[stay]):
        n_win += 1
        cut_copies = copies_by(tw)
        exposed = False
        for t0, draw in draws.items():
            results = [r for r in draw if ld._number(r["value"]) is not None]
            if not results:
                continue
            anchor = next((r for r in results if r["name"].startswith("pH")), results[0])
            if anchor["a"] > tw:          # the specimen row is not readable yet
                continue
            console = ld._vote(results, all_copies) if all_copies else None
            if console is None:
                continue
            readable = [r for r in results if r["a"] <= tw]
            locked = ld._vote(readable, cut_copies) if cut_copies and readable else None
            if console != locked:
                exposed = True
                draws_exposed += 1
                kinds[f"{locked} -> {console}"] += 1
        if exposed:
            n_exp += 1
            per_stay[stay] += 1

print(f"windows {n_win}, stays {len(wins)}; exposed windows {n_exp} ({100 * n_exp / n_win:.1f} %) "
      f"in {len(per_stay)} stays; window x draw pairs {draws_exposed}")
for k, v in kinds.most_common():
    print(f"  time-locked {k}: {v}")
