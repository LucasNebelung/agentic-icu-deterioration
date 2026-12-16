#!/usr/bin/env python
"""Does the bedside monitor's clock agree with the chart's? One verdict per eligible stay.

    python oracle/bin/clock_screen.py --out oracle/runs/pool_clock_screen.parquet

Check C of the LightGBM notebooks, run over the whole eligible pool before anything is
sampled. No model call. The waveform record and the chart are two clocks; on two of 43
RealICU-sampled stays they disagreed by an hour, which would hand a monitor-reading model
data from the wrong hour (possibly the future). A stay that fails is excluded, not shifted.

The rule, unchanged from the notebooks:
* **cuff**: charted non-invasive mean pressure (itemid 220181) is a discrete event the monitor
  posts; the stay passes when the median |charted - monitor| is <= 1 mmHg at some lag within
  +-5 min (at least 5 matched readings).
* **no cuff**: heart rate (220045) decides, weakly - the stay fails only when the rate agrees
  clearly better an hour away (median at -60 or +60 min < 0.7 x the best within +-5 min).
* neither overlaps: "unverifiable", reported, not excluded.

Monitor minutes come from the full-cohort module's raw matrix (work_full/raw_X.npy: hourly
rows from 4 h, 1,440 one-minute lags each), so this screen reads exactly what the students read.
Since 2026-09-25 a second work dir, work_add, holds the 533 stays added when FIDDLE was dropped;
each stay is read from whichever dir built it.

--previous: an earlier screen. Its patients keep the stay and the verdict it gave them (a new,
lower-numbered stay of theirs does not replace one already screened, sampled or labelled), and
only the remaining patients are screened.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from icu_gold import extract as ex  # noqa: E402

EWS_DIRS = [ex.FEATURES / d for d in ("work_full", "work_add")]
ORDER = ["HR", "PULSE", "SBP", "DBP", "MAP", "NBPS", "NBPD", "NBPM", "SPO2", "RESP", "CVP"]
LB = 1440
CHARTED = {"HR": 220045, "NBPM": 220181}
LAGS = range(-120, 121)

parser = argparse.ArgumentParser()
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--max-los-h", type=float, default=120.0)
parser.add_argument("--previous", type=Path, help="earlier screen whose patients are kept as screened")
args = parser.parse_args()

con = ex.connect()
ex._note_counts(con)
where = ex.GOLD_STAY_FILTER.replace("o.split = 'train'\n  AND", "").replace(
    "o.los_h BETWEEN 4 AND 120", f"o.los_h BETWEEN 4 AND {args.max_los_h}")
pool = con.execute(f"SELECT o.split AS split, {ex._COHORT_COLUMNS} {ex._COHORT_FROM} "
                   f"WHERE {where}").df()
pool = pool.sort_values(["subject_id", "icustay_id"]).drop_duplicates("subject_id")
previous = pd.read_parquet(args.previous) if args.previous else None
if previous is not None:
    pool = pool[~pool.subject_id.isin(previous.subject_id)]
    print(f"--previous: {len(previous)} patients kept as screened; screening {len(pool)} others",
          flush=True)
died = pool.death_h.notna() & (pool.death_h <= pool.los_h)
pool["cell"] = died.map({True: "D", False: "S"}) + "_" + (pool.los_h >= 96).map(
    {True: "long", False: "short"})
print(f"pool: {len(pool)} patients", pool.groupby("split").size().to_dict(), flush=True)

ids = ",".join(map(str, pool.icustay_id))
chart = con.execute(f"""
    SELECT c.icustay_id, c.itemid, c.valuenum,
           date_diff('second', s.intime, c.charttime) / 60.0 AS t
    FROM CHARTEVENTS c JOIN ICUSTAYS s USING (icustay_id)
    WHERE c.icustay_id IN ({ids}) AND c.itemid IN ({",".join(map(str, CHARTED.values()))})
      AND c.valuenum IS NOT NULL AND coalesce(c.error, 0) = 0""").df()
chart_by = {k: g for k, g in chart.groupby("icustay_id")}

SOURCES = {}                                     # icustay_id -> (grid, row indices, raw matrix, lag-0 offset)
for ews in EWS_DIRS:
    if not (ews / "raw_X.npy").exists():
        continue
    g = pd.read_parquet(ews / "grid.parquet", columns=["icustay_id", "t_h"]).reset_index(drop=True)
    x = np.load(ews / "raw_X.npy", mmap_mode="r")
    # lag 0 is minute t - L0: L0 = 1 since 2026-09-29 (build_raw.py), 0 for older matrices
    meta = ews / "raw_meta.json"
    l0 = json.loads(meta.read_text())["lag0_minutes_before_t"] if meta.exists() else 0
    for stay, idx in g.groupby("icustay_id").indices.items():
        assert stay not in SOURCES, f"stay {stay} built in two work dirs"
        SOURCES[stay] = (g, idx, x, l0)


def monitor(stay, vital):
    """Minute -> value for one channel, stitched from the hourly rows."""
    vi, series = ORDER.index(vital), {}
    if stay not in SOURCES:
        return pd.Series(dtype=float)
    grid, rows, raw, l0 = SOURCES[stay]
    for n, r in enumerate(rows):
        t = int(round(grid.t_h.iat[r] * 60))
        span = LB if n == 0 else 60              # the first row reaches back 24 h; later ones 1 h
        x = np.asarray(raw[r, vi * LB: vi * LB + span])
        for k in np.flatnonzero(np.isfinite(x)):
            series[t - l0 - k] = float(x[k])
    return pd.Series(series)


def scan(stay, vital):
    ch = chart_by.get(stay)
    if ch is None:
        return None
    ch = ch[ch.itemid == CHARTED[vital]]
    wf = monitor(stay, vital)
    if ch.empty or wf.empty:
        return None
    base, value = np.floor(ch.t.to_numpy()).astype(int), ch.valuenum.to_numpy()
    out = {}
    for lag in LAGS:
        m = wf.reindex(base + lag).to_numpy()
        ok = np.isfinite(m)
        if ok.sum() >= 5:
            out[lag] = (int(ok.sum()), float(np.median(np.abs(value[ok] - m[ok]))))
    return pd.DataFrame(out, index=["n", "med"]).T if out else None


rows = []
for i, stay in enumerate(pool.icustay_id, 1):
    rec = {"icustay_id": int(stay)}
    for vital in ("NBPM", "HR"):
        s = scan(stay, vital)
        if s is None or 0 not in s.index:
            rec[f"{vital}_n"] = 0
            continue
        near = s.loc[-5:5]
        rec.update({f"{vital}_n": int(s.n[0]), f"{vital}_near0": near.med.min(),
                    f"{vital}_best_lag": int(s.med.idxmin()), f"{vital}_best": s.med.min(),
                    f"{vital}_m60": s.med.get(-60, np.nan), f"{vital}_p60": s.med.get(60, np.nan)})
    if rec.get("NBPM_n", 0) > 0:
        ok = rec["NBPM_near0"] <= 1.0
        rec["verdict"], rec["basis"] = ("pass" if ok else "fail"), "cuff"
    elif rec.get("HR_n", 0) > 0:
        hour = np.nanmin([rec["HR_m60"], rec["HR_p60"]])
        bad = np.isfinite(hour) and hour < 0.7 * rec["HR_near0"]
        rec["verdict"], rec["basis"] = ("fail" if bad else "pass"), "heart rate"
    else:
        rec["verdict"], rec["basis"] = "unverifiable", "no overlap"
    rows.append(rec)
    if i % 250 == 0:
        print(f"  {i}/{len(pool)}", flush=True)

res = pool[["subject_id", "icustay_id", "split", "cell", "los_h", "first_careunit"]].merge(
    pd.DataFrame(rows), on="icustay_id")
if previous is not None:
    res = pd.concat([previous, res], ignore_index=True)
args.out.parent.mkdir(parents=True, exist_ok=True)
res.to_parquet(args.out)
print("\nverdict by split:")
print(pd.crosstab(res.split, res.verdict, margins=True))
print("\nverdict by basis:")
print(pd.crosstab(res.basis, res.verdict, margins=True))
fail = res[res.verdict == "fail"]
print("\nfailing stays: best lag (cuff where present, else heart rate):")
lag = fail.NBPM_best_lag.where(fail.basis == "cuff", fail.HR_best_lag)
print(lag.value_counts().sort_index().to_string())
print("\nfailing by split x cell:")
print(pd.crosstab(fail.split, fail.cell, margins=True))
print("wrote", args.out)
