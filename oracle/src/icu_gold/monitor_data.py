"""Where the monitor numbers come from: one minute table per ICU stay, the single source for the agent, the Oracle
and the LightGBM parity features (information parity, 2026-11-27; the planning note PLAN_PARITY.md).

``load_minutes`` reads ``oracle/runs/monitor_minutes/<icustay_id>.parquet`` (written by
``oracle/bin/build_monitor_minutes.py``) and, where the file is missing and ``wfdb`` is installed, builds it on the
spot with the same rules. ``rhythm_rows`` turns the nurse-charted heart rhythm (CHARTEVENTS 220048) into the rows
``monitor_view.build`` takes.

Rules (taken from the existing readers):
* records: every numerics record of the stay in the LightGBM work dirs' ``full_records.parquet``; overlapping minutes
  averaged (``build_raw.py``);
* minute index: ceil of the record's exact start (``build_raw.first_minute``): minute m covers
  [intime + m, intime + m + 1), so a reader at t may use minutes m < t;
* a channel reading zero throughout a record is unconnected (``build_raw.py``); values outside the physiological range
  are dropped (``mimic_waveforms.SIGNAL_VALID_RANGES``);
* ECG analysis: ST per lead (monitor value; headers say "uV" or "unknown", magnitudes are those of millimetres),
  irregular-rhythm %, ventricular ectopic beats per minute (``PVC Count``, else ``PVC Rate per Minute``,
  ``build_ecg.py``), supraventricular ectopic beats per minute (``SVPB Count``) and paced-beat %. The opaque rhythm and
  ectopic status codes are not read (no codebook; 2026-11-27).
"""
from __future__ import annotations

import math
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

WORKSPACE = Path(__file__).resolve().parents[3]
FEATURES = WORKSPACE / "lightgbm_deterioration_model" / "features"
MINUTES_DIR = Path(os.environ.get("MONITOR_MINUTES_DIR") or WORKSPACE / "oracle" / "runs" / "monitor_minutes")
MIRROR = Path(os.environ.get("MIMIC3_WFDB_DIR") or Path.home() / "!Developing_Code/Datasets/mimic3wdb-matched")
RHYTHM_ITEMID = 220048          # MetaVision "Heart Rhythm", charted by the nurse

norm = lambda s: re.sub(r"[^A-Z0-9]", "", str(s).upper())
#: monitor signal name (normalised) -> channel
NAMES = {
    "HR": "HR",
    "ABPSYS": "SBP", "ARTSYS": "SBP", "AR1SYS": "SBP", "ARTBPSYSTOLIC": "SBP",
    "ABPDIAS": "DBP", "ARTDIAS": "DBP", "AR1DIAS": "DBP", "ARTBPDIASTOLIC": "DBP",
    "ABPMEAN": "MAP", "ARTMEAN": "MAP", "AR1MEAN": "MAP", "ARTBPMEAN": "MAP",
    "NBPSYS": "NBPS", "NBPDIAS": "NBPD", "NBPMEAN": "NBPM",
    "SPO2": "SPO2", "RESP": "RESP", "CVP": "CVP",
    "STI": "ST_I", "STII": "ST_II", "STIII": "ST_III", "STV": "ST_V",
    "STAVR": "ST_aVR", "STAVL": "ST_aVL", "STAVF": "ST_aVF", "STMCL": "ST_MCL",
    "IRREGULARHRPERCENT": "IRREG_PCT", "PVCCOUNT": "PVC_N", "PVCRATEPERMINUTE": "PVC_RATE",
    "SVPBCOUNT": "SVPB_PM", "PACEDBEATPERCENT": "PACED_PCT",
}
RANGES = {"HR": (10, 300), "SBP": (10, 300), "DBP": (5, 200), "MAP": (5, 250), "NBPS": (10, 300),
          "NBPD": (5, 200), "NBPM": (5, 250), "SPO2": (20, 100), "RESP": (1, 80), "CVP": (-5, 60),
          "IRREG_PCT": (0, 100), "PACED_PCT": (0, 100), "PVC_N": (0, 300), "PVC_RATE": (0, 300), "SVPB_PM": (0, 300)}
VITALS = ["HR", "SBP", "DBP", "MAP", "NBPS", "NBPD", "NBPM", "SPO2", "RESP", "CVP"]
ECG = ["ST_I", "ST_II", "ST_III", "ST_V", "ST_aVR", "ST_aVL", "ST_aVF", "ST_MCL",
       "IRREG_PCT", "PVC_PM", "SVPB_PM", "PACED_PCT"]
COLUMNS = VITALS + ECG


def first_minute(rec, row) -> int:
    """build_raw.first_minute: the minute the record's first minute is filed under, rounded up."""
    if getattr(rec, "base_date", None) is not None and getattr(rec, "base_time", None) is not None:
        exact = pd.Timestamp(datetime.combine(rec.base_date, rec.base_time))
        return math.ceil((exact - row.intime).total_seconds() / 60.0)
    return math.ceil((row.start - row.intime).total_seconds() / 60.0 + 1)


def all_records() -> pd.DataFrame:
    parts = [pd.read_parquet(FEATURES / d / "full_records.parquet") for d in ("work_full", "work_add")
             if (FEATURES / d / "full_records.parquet").exists()]
    return pd.concat(parts).drop_duplicates(["icustay_id", "record"]) if parts else pd.DataFrame()


def minutes_for_stay(records: pd.DataFrame):
    """(minute table, records used) from the numerics records of one stay; needs ``wfdb``."""
    import wfdb  # noqa: PLC0415 - only building needs it
    parts, used = [], []
    for row in records.itertuples():
        d, base = row.record.rsplit("/", 1)
        if not (MIRROR / d / f"{base}.hea").exists():
            continue
        try:
            rec = wfdb.rdrecord(str(MIRROR / d / base))
        except Exception:  # noqa: BLE001 - an unreadable record is skipped and not listed
            continue
        if rec.p_signal is None or rec.sig_len == 0:
            continue
        cols = [(i, NAMES[norm(n)]) for i, n in enumerate(rec.sig_name) if norm(n) in NAMES]
        per = max(1, int(round(rec.fs * 60)))
        n = (rec.sig_len // per) * per
        if not cols or n == 0:
            continue
        sig = rec.p_signal[:n].astype("float64")
        frame = {}
        for i, ch in cols:
            x = sig[:, i].copy()
            if not ch.startswith("ST_") and np.nanmax(np.abs(np.nan_to_num(x))) == 0:
                continue                                  # unconnected channel: zero throughout
            lo, hi = RANGES.get(ch, (-np.inf, np.inf))
            x[(x < lo) | (x > hi)] = np.nan
            with np.errstate(all="ignore"), np.testing.suppress_warnings() as sup:
                sup.filter(RuntimeWarning)
                frame.setdefault(ch, []).append(np.nanmean(x.reshape(-1, per), axis=1))
        if not frame:
            continue
        with np.testing.suppress_warnings() as sup:
            sup.filter(RuntimeWarning)
            df = pd.DataFrame({ch: np.nanmean(np.vstack(v), axis=0) if len(v) > 1 else v[0]
                               for ch, v in frame.items()})
        df.index = np.arange(len(df)) + first_minute(rec, row)
        parts.append(df)
        used.append(row.record)
    if not parts:
        return None, used
    m = pd.concat(parts).groupby(level=0).mean().sort_index()
    pvc = m["PVC_N"] if "PVC_N" in m else None
    rate = m["PVC_RATE"] if "PVC_RATE" in m else None
    m["PVC_PM"] = (pvc.combine_first(rate) if pvc is not None and rate is not None
                   else (pvc if pvc is not None else rate))
    m = m.reindex(columns=COLUMNS).astype("float32")
    m.index.name = "minute"
    return m, used


def load_minutes(icustay_id: int, build_if_missing: bool = True) -> Optional[pd.DataFrame]:
    """The stay's minute table (all minutes, no cut); None if the stay has no monitor record."""
    path = MINUTES_DIR / f"{int(icustay_id)}.parquet"
    if path.exists():
        m = pd.read_parquet(path)
        m.index = m.index.astype(int)
        return m
    if not build_if_missing:
        return None
    try:
        import wfdb  # noqa: F401, PLC0415
    except ImportError:
        return None
    recs = all_records()
    m, _ = minutes_for_stay(recs[recs.icustay_id == int(icustay_id)]) if len(recs) else (None, [])
    if m is not None:
        MINUTES_DIR.mkdir(parents=True, exist_ok=True)
        m.to_parquet(path)
    return m


def rhythm_rows(chart: pd.DataFrame, intime) -> pd.DataFrame:
    """Nurse-charted heart rhythm as rows (minute charted, minute available, value) for ``monitor_view.build``.

    ``chart`` holds CHARTEVENTS rows (itemid, charttime, storetime, value; error rows already dropped or flagged).
    Available = the later of charted and stored, the rule every chart row follows.
    """
    if chart is None or len(chart) == 0:
        return pd.DataFrame(columns=["minute", "available", "value"])
    c = chart[chart["itemid"].astype("Int64") == RHYTHM_ITEMID]
    if "error" in c:
        c = c[c["error"].fillna(0) != 1]
    c = c[c["value"].notna()]
    if c.empty:
        return pd.DataFrame(columns=["minute", "available", "value"])
    ct = pd.to_datetime(c["charttime"])
    st = pd.to_datetime(c["storetime"]) if "storetime" in c else ct
    av = pd.concat([ct, st.fillna(ct)], axis=1).max(axis=1)
    intime = pd.Timestamp(intime)
    return pd.DataFrame({"minute": (ct - intime).dt.total_seconds().to_numpy() / 60.0,
                         "available": (av - intime).dt.total_seconds().to_numpy() / 60.0,
                         "value": c["value"].astype(str).str.strip().to_numpy()}).sort_values("minute")
