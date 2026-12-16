"""Continuous-monitoring design matrix.

Grid      hourly over the whole ICU stay, from t=4h (FIDDLE's ARF/Shock
          populations exclude onset before 4h, so earlier points have no
          defined label).
Lookback  the model only ever sees the trailing 24 h: features come from
          [t-24h, t], clipped at ICU admission.
Labels    ARF    onset in (t, t+4h]
          Shock  onset in (t, t+4h]
          Mort   death in (t, t+48h]
Censoring a stay contributes no grid point at or after its own onset - once
          the patient has the condition they are out, not a standing negative.
"""
import sys, warnings
from pathlib import Path
import math
from datetime import datetime
import numpy as np, pandas as pd, wfdb

warnings.filterwarnings("ignore")
import os
SCR = Path(os.environ.get("EWS_DIR") or Path(__file__).parent)  # EWS_DIR: data/work dir
MIRROR = Path(os.environ.get("MIMIC3_WFDB_DIR") or "~/!Developing_Code/Datasets/mimic3wdb-matched").expanduser()
PARQ = Path(os.environ.get("MIMIC3_PARQUET_DIR") or "~/!Developing_Code/Datasets/mimic-iii_parquet").expanduser()
LOOKBACK_H = 24.0
# Overrides for the oracle label grid: 30-minute rows from t=0.5 h, kept even when no
# monitor record overlaps the lookback, so every Oracle window has a row. The defaults
# reproduce the EWS grid exactly.
T0 = float(os.environ.get("GRID_T0_H", 4.0))
STEP_H = float(os.environ.get("GRID_STEP_H", 1.0))
KEEP_EMPTY = os.environ.get("GRID_KEEP_EMPTY") == "1"
H_ARF = H_SHK = 4.0
H_MORT = 48.0

CANON = {
    "HR": ["HR"], "PULSE": ["PULSE"],
    "SBP": ["ABP SYS", "ABPSys", "ART SYS", "ARTSys", "AR1 SYS"],
    "DBP": ["ABP DIAS", "ABPDias", "ART DIAS", "ARTDias", "AR1 DIAS"],
    "MAP": ["ABP MEAN", "ABPMean", "ART MEAN", "ARTMean", "AR1 MEAN"],
    "NBPS": ["NBP SYS", "NBPSys"], "NBPD": ["NBP DIAS", "NBPDias"],
    "NBPM": ["NBP MEAN", "NBPMean"],
    "SPO2": ["SpO2", "SPO2", "%SpO2"], "RESP": ["RESP", "Resp"], "CVP": ["CVP"],
}
LOOKUP = {v.strip().upper(): k for k, vs in CANON.items() for v in vs}
VITALS = list(CANON)

recs = pd.read_parquet(SCR / "full_records.parquet")
cohort = pd.read_parquet(SCR / "cohort_cont_selected.parquet")
adm = pd.read_parquet(PARQ / "ADMISSIONS.parquet")[["hadm_id", "deathtime"]]
ics = pd.read_parquet(PARQ / "ICUSTAYS.parquet")[["icustay_id", "hadm_id"]]
cohort = cohort.merge(ics, on="icustay_id", how="left").merge(adm, on="hadm_id", how="left")
cohort["death_h"] = (pd.to_datetime(cohort.deathtime) - cohort.intime).dt.total_seconds() / 3600



def first_minute(rec, r):
    """The minute index the record's first minute is filed under, from ICU admission.

    Rounded UP from the record's exact start in its header, so a minute never holds
    samples from after the minute it is filed under. Until 2026-10-14 the start came
    from the record name, which has no seconds, and was rounded to the nearest minute:
    in 90 % of records the minute read as t-1 ran past the window edge (median 28 s,
    up to 76 s). Without a header date, the name's minute plus one is the safe bound.
    """
    if getattr(rec, "base_date", None) is not None and getattr(rec, "base_time", None) is not None:
        exact = pd.Timestamp(datetime.combine(rec.base_date, rec.base_time))
        return math.ceil((exact - r.intime).total_seconds() / 60.0)
    return math.ceil((r.start - r.intime).total_seconds() / 60.0 + 1)

def minutes_for_stay(grp):
    """All records of one stay -> DataFrame indexed by minute-since-intime."""
    parts = []
    for _, r in grp.iterrows():
        d, base = r.record.rsplit("/", 1)
        hea = MIRROR / d / f"{base}.hea"
        if not (MIRROR / d).exists() or not hea.exists():
            continue
        try:
            rec = wfdb.rdrecord(str(hea.with_suffix("")))
        except Exception:
            continue
        if rec.p_signal is None or rec.sig_len == 0:
            continue
        sig = rec.p_signal.astype("float32")
        for i in range(rec.n_sig):                      # unconnected -> flat 0, not NaN
            if np.nanmax(np.abs(np.nan_to_num(sig[:, i]))) == 0:
                sig[:, i] = np.nan
        per = max(1, int(round(rec.fs * 60)))
        n = (rec.sig_len // per) * per
        if n == 0:
            continue
        b = np.nanmean(sig[:n].reshape(-1, per, rec.n_sig), axis=1)
        cols = [(i, LOOKUP[nm.strip().upper()]) for i, nm in enumerate(rec.sig_name)
                if nm.strip().upper() in LOOKUP]
        if not cols:
            continue
        df = pd.DataFrame(b[:, [i for i, _ in cols]], columns=[c for _, c in cols])
        df = df.T.groupby(level=0).mean().T
        df.index = np.arange(len(df)) + first_minute(rec, r)
        parts.append(df)
    if not parts:
        return None
    return pd.concat(parts).groupby(level=0).mean().sort_index()


rows = []
for stay, grp in recs.groupby("icustay_id"):
    c = cohort[cohort.icustay_id == stay]
    if c.empty:
        continue
    c = c.iloc[0]
    m = minutes_for_stay(grp)
    if m is None or m.empty:
        continue
    los = float(c.los_h)
    end = los if pd.isna(c.death_h) else min(los, float(c.death_h))
    for t in np.arange(T0, end + 1e-9, STEP_H):
        # Minutes up to t-1 (.loc is inclusive). Minute t, [t, t+1), lies after the edge
        # of the window assessed at t; it was read until 2026-09-29 (build_raw.py).
        w = m.loc[max(0, (t - LOOKBACK_H) * 60): t * 60 - 1]
        if w.empty and not KEEP_EMPTY:
            continue
        r = {"icustay_id": stay, "subject_id": int(c.subject_id), "t_h": t,
             "is_test": int(c.is_test), "los_h": los, "n_minutes": len(w)}
        for v in VITALS:
            s = w[v].dropna() if v in w else pd.Series(dtype=float)
            if len(s) == 0:
                r.update({f"{v}_{k}": np.nan for k in
                          ("mean", "std", "min", "max", "last", "slope", "n")})
                continue
            r[f"{v}_mean"] = s.mean(); r[f"{v}_std"] = s.std()
            r[f"{v}_min"] = s.min(); r[f"{v}_max"] = s.max()
            r[f"{v}_last"] = s.iloc[-1]; r[f"{v}_n"] = len(s)
            r[f"{v}_slope"] = (np.polyfit(s.index.values.astype(float), s.values, 1)[0]
                               if len(s) > 2 else np.nan)
        # --- labels, with censoring at the patient's own onset ---
        for nm, onset, hz in (("arf", c.arf_onset, H_ARF), ("shk", c.shk_onset, H_SHK)):
            lab = c[f"{nm}_lab"]
            if pd.isna(lab):
                r[nm] = np.nan
            elif pd.isna(onset):
                r[nm] = 0
            elif t >= onset:
                r[nm] = np.nan                      # already has it -> out
            else:
                r[nm] = int(onset <= t + hz)
        d = c.death_h
        r["mort"] = np.nan if pd.isna(c.mort_lab) else (
            int((not pd.isna(d)) and t < d <= t + H_MORT))
        rows.append(r)

G = pd.DataFrame(rows)
G.to_parquet(SCR / "grid.parquet")
print(f"grid: {len(G):,} rows from {G.icustay_id.nunique()} stays "
      f"({G.subject_id.nunique()} patients)")
print(f"points per stay: median {G.groupby('icustay_id').size().median():.0f}")
print(f"minutes in the 24h window: median {G.n_minutes.median():.0f} of 1440")
for t in ("arf", "shk", "mort"):
    s = G[t].dropna()
    print(f"  {t:5s} {len(s):7,} rows  {s.mean()*100:5.2f}% positive  "
          f"({G[G[t] == 1].icustay_id.nunique()} stays ever positive)")
