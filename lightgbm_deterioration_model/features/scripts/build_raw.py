"""Raw minutely feature matrix: the past 24 h at 1-minute resolution, flattened.

11 vitals x 1440 minute slots = 15,840 features per prediction.

Rows and labels are taken verbatim from grid.parquet, so this is a controlled
swap of the feature representation only - same cohort, same grid, same labels.

Columns are indexed by LAG, not by absolute minute: lag 0 is the last minute
BEFORE t (minute t-1, i.e. [t-1, t)), lag 1439 is 24 h earlier. That aligns "most
recent minute" across rows regardless of how much history a stay has; absolute
indexing would put a t=4h row's data in completely different columns from a t=50h
row's.

Edge rule changed 2026-09-29 (an external review, point 4). Until then lag 0 was
minute t itself, [t, t+1): the half hour [t-30, t) is assessed at t, so every row
read one minute past the edge - in all 126 Oracle stays, with a monitor value in
91% of windows - while the blinded agent's Vitals tool stops before t. Now the ML
and the agent read the same minutes. Matrices built before the change (work_full,
work_add until rebuilt) have no raw_meta.json; readers that turn lags back into
minutes use `lag0_minutes_before_t` from that file and default to 0 without it.

Written to a float32 memmap (65,139 x 15,840 = 4.1 GB) rather than a DataFrame,
because the dense version does not comfortably fit alongside LightGBM in 15 GB.
"""
import warnings
from pathlib import Path
import math
from datetime import datetime
import numpy as np, pandas as pd, wfdb

warnings.filterwarnings("ignore")
import json
import os
SCR = Path(os.environ.get("EWS_DIR") or Path(__file__).parent)  # EWS_DIR: data/work dir
MIRROR = Path(os.environ.get("MIMIC3_WFDB_DIR") or "~/!Developing_Code/Datasets/mimic3wdb-matched").expanduser()
LOOKBACK_MIN = 1440
#: Lag 0 is this many minutes before t (see the docstring). Written to raw_meta.json.
LAG0_MINUTES_BEFORE_T = 1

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

G = pd.read_parquet(SCR / "grid.parquet").reset_index(drop=True)
recs = pd.read_parquet(SCR / "full_records.parquet")
n_rows, n_feat = len(G), len(VITALS) * LOOKBACK_MIN
print(f"{n_rows:,} rows x {n_feat:,} features "
      f"({n_rows*n_feat*4/1e9:.2f} GB float32)", flush=True)

X = np.lib.format.open_memmap(SCR / "raw_X.npy", mode="w+",
                              dtype="float32", shape=(n_rows, n_feat))
X[:] = np.nan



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
    parts = []
    for _, r in grp.iterrows():
        d, base = r.record.rsplit("/", 1)
        hea = MIRROR / d / f"{base}.hea"
        if not hea.exists():
            continue
        try:
            rec = wfdb.rdrecord(str(hea.with_suffix("")))
        except Exception:
            continue
        if rec.p_signal is None or rec.sig_len == 0:
            continue
        sig = rec.p_signal.astype("float32")
        for i in range(rec.n_sig):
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


by_stay = {s: g for s, g in recs.groupby("icustay_id")}
done = 0
for stay, idx in G.groupby("icustay_id").groups.items():
    grp = by_stay.get(stay)
    if grp is None:
        continue
    m = minutes_for_stay(grp)
    if m is None or m.empty:
        continue
    for v in VITALS:
        if v not in m:
            m[v] = np.nan
    m = m[VITALS]
    for ridx in idx:
        t_min = int(round(G.t_h.iat[ridx] * 60))
        # lag k  <->  absolute minute (t_min - 1 - k), k = 0 .. 1439. Minute t_min is
        # [t, t+1), after the edge of the window assessed at t, so it is never read.
        last = t_min - LAG0_MINUTES_BEFORE_T
        want = np.arange(last, last - LOOKBACK_MIN, -1)
        block = m.reindex(want).to_numpy(dtype="float32")     # (1440, 11)
        X[ridx] = block.T.reshape(-1)                          # vital-major
    done += 1
    if done % 100 == 0:
        print(f"  {done} stays", flush=True)

X.flush()
cols = [f"{v}_lag{k}" for v in VITALS for k in range(LOOKBACK_MIN)]
pd.Series(cols).to_frame("feature").to_parquet(SCR / "raw_cols.parquet")
(SCR / "raw_meta.json").write_text(json.dumps(
    {"lag0_minutes_before_t": LAG0_MINUTES_BEFORE_T,
     "rule": "lag k is minute t - 1 - k; minute t, [t, t+1), lies after the window edge",
     # 2026-10-14: minutes are filed from the header's exact start, rounded up (first_minute)
     "minute_rule": "exact_start_ceil"}))
filled = np.isfinite(X[::50]).mean()
print(f"\nwrote raw_X.npy  {X.shape}  non-NaN {filled*100:.1f}%")
