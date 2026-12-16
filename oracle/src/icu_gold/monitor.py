"""The bedside monitor at one value per minute, for the physician console.

2026-09-29 (an external review, point 3): physicians read the same record as the
blinded agent, and the agent reads the monitor minute by minute. The console's vitals
overview therefore gets a fourth view beside "last 6 h / last 24 h / all": the monitor
itself, one value per minute over the last six hours before the edge of the half hour.

The minutes come from the waveform students' raw matrices (``lightgbm_deterioration_model/features/<dir>/raw_X.npy``,
built by ``build_raw.py``): one row per grid time t, eleven channels x 1,440 lags. Lag k is
minute t - L0 - k, with L0 from ``raw_meta.json`` (1 since the edge fix of 2026-09-29, 0 for
older matrices without the file). Whatever the matrix, a minute at or after the window's
end is never returned: minute m is [m, m+1), so m < end.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

EWS = Path(__file__).resolve().parents[3] / "lightgbm_deterioration_model" / "features"
#: Searched in this order: the Oracle-grid matrices first (every labelled stay, 30-minute
#: rows, current edge rule), then the hourly full-cohort ones.
DIRS = ("work_gold_all", "work_add", "work_full")
ORDER = ["HR", "PULSE", "SBP", "DBP", "MAP", "NBPS", "NBPD", "NBPM", "SPO2", "RESP", "CVP"]
LB = 1440
SPAN_MIN = 360


@lru_cache(maxsize=None)
def _source(folder):
    d = EWS / folder
    if not (d / "raw_X.npy").exists() or not (d / "grid.parquet").exists():
        return None
    grid = pd.read_parquet(d / "grid.parquet", columns=["icustay_id", "t_h"]).reset_index(drop=True)
    meta = d / "raw_meta.json"
    l0 = json.loads(meta.read_text())["lag0_minutes_before_t"] if meta.exists() else 0
    t_min = np.round(grid.t_h.to_numpy() * 60).astype(int)
    return {"grid": grid, "t_min": t_min, "l0": l0, "raw": np.load(d / "raw_X.npy", mmap_mode="r"),
            "rows": grid.groupby("icustay_id").indices}


def minutes(icustay_id, end_min, span=SPAN_MIN):
    """{channel: [[minute, value], ...]} for minutes end-span .. end-1, or None if no matrix has the stay."""
    if icustay_id is None:
        return None
    end_min = int(end_min)
    for folder in DIRS:
        src = _source(folder)
        if src is None or int(icustay_id) not in src["rows"]:
            continue
        rows = src["rows"][int(icustay_id)]
        t = src["t_min"][rows]
        # the first row at or after the edge whose 24 h reach still covers the span
        ok = (t >= end_min) & (t - src["l0"] - (LB - 1) <= end_min - span)
        if not ok.any():
            continue
        r = rows[np.flatnonzero(ok)[0]]
        base = int(src["t_min"][r]) - src["l0"]            # minute of lag 0
        row = np.asarray(src["raw"][r]).reshape(len(ORDER), LB)
        lags = np.arange(LB)
        minute = base - lags
        keep = (minute >= end_min - span) & (minute < end_min)
        out = {}
        for i, ch in enumerate(ORDER):
            v = row[i, keep]
            m = minute[keep]
            fin = np.isfinite(v)
            if fin.any():
                out[ch] = [[int(a), round(float(b), 1)] for a, b in sorted(zip(m[fin], v[fin]))]
        return {"channels": out, "span_min": span, "source": folder}
    return None


#: What the console's Record draws from the monitor: heart rate, the arterial line,
#: the cuff (its readings sit at their minute, ~every 30 min) and SpO2.
STAY_CHANNELS = ("HR", "SBP", "DBP", "MAP", "NBPS", "NBPD", "SPO2")


@lru_cache(maxsize=64)
def stay(icustay_id, end_min, channels=STAY_CHANNELS):
    """Every monitored minute of the stay before ``end_min``, compact, for the Record view.

    Since 2026-10-05 the Record's chart draws heart rate and blood pressure from
    the monitor, as an anaesthesia record does, over the whole time axis rather than the
    last six hours. One raw-matrix row reaches 24 h back, so the rows of the stay are
    stitched; minutes at or after the edge are never returned, as in ``minutes``.
    Returns {"start": first minute, "channels": {ch: [value or None per minute]}}.
    """
    if icustay_id is None:
        return None
    end_min = int(end_min)
    for folder in DIRS:
        src = _source(folder)
        if src is None or int(icustay_id) not in src["rows"]:
            continue
        rows = src["rows"][int(icustay_id)]
        base = src["t_min"][rows] - src["l0"]               # minute of lag 0, per row
        use = base - (LB - 1) < end_min                      # rows reaching before the edge
        if not use.any():
            continue
        rows, base = rows[use], base[use]
        lo = int(base.min() - (LB - 1))
        out = np.full((len(ORDER), end_min - lo), np.nan, dtype=np.float32)
        covered = lo - 1                                     # last minute already filled
        for r, b in sorted(zip(rows, base), key=lambda x: x[1]):
            first, last = max(int(b) - (LB - 1), covered + 1), min(int(b), end_min - 1)
            if last < first:
                continue
            block = np.asarray(src["raw"][r]).reshape(len(ORDER), LB)
            lags = int(b) - np.arange(first, last + 1)       # minute m sits at lag b - m
            out[:, first - lo:last - lo + 1] = block[:, lags]
            covered = last
        idx = [ORDER.index(c) for c in channels]
        has = np.isfinite(out[idx]).any(axis=0)
        if not has.any():
            return None
        a, z = int(np.flatnonzero(has)[0]), int(np.flatnonzero(has)[-1]) + 1
        return {"start": lo + a, "source": folder,
                "channels": {c: [None if not np.isfinite(v) else round(float(v), 1)
                                 for v in out[i, a:z]] for c, i in zip(channels, idx)}}
    return None
