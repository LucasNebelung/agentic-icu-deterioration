"""ECG-analytics block from the waveform numerics: ST segments, HRV, ectopy burden.

Why this block is provenance-CLEANER than what B0 already uses
-------------------------------------------------------------
These are pure bedside-monitor algorithm output. They require only ECG electrodes,
which every ICU patient has. B0's arterial MAP (44% of rows) and CVP (19%) require a
line somebody DECIDED to place, and that decision tracks severity. So on the stated
criterion - automatically monitored, no human ordering - these are the stronger
features, not the weaker ones.

Three channel classes, treated differently
------------------------------------------
continuous   ST-V/III/II/I, HR Variability, pNN50 %, Irregular HR %, PVC Rate/min
             -> circEWS-style stats over 1/4/12/24 h.
counts       PVC / SVPB / Ectopic / Normal / All Beat Count. VERIFIED per-interval,
             NOT cumulative (`All Beat Count` median 97 at 1 sample/min = beats that
             minute).

             TWO MUTUALLY EXCLUSIVE MONITOR PACKAGES (measured 2026-09-17):
               A  Normal/SVPB/PVC/All Beat Count      1,472 stays (49.1%)
               B  Ectopic Count, PVC Rate per Minute  1,631 stays (54.4%)
               both                                     119 stays ( 4.0%)
             Within each package overlap is perfect; across them it is ~nil. A ratio
             whose numerator is package B and denominator package A is therefore
             undefined for 96% of stays - that is why the first build gave ect_frac
             0.0% coverage. Union of A and B is 2,984 stays = 99.5%, so the two are
             HARMONISED into per-minute rates, doubling ectopy coverage from ~50%
             to ~99.5%. Distributions confirm the units match (PVC Count mean 0.99 /
             p99 20 / max 120 vs PVC Rate/min 0.77 / 10.7 / 120.5).

             `Ectopic Count` is EVENT-TRIGGERED, not continuous: 0% zeros over 53,748
             minutes at a fifth the density of the dense channels. A missing value
             means "no ectopics that minute", not "not measured", so it is zero-filled
             - but ONLY on minutes where a dense companion channel proves the monitor
             was reporting, so true recording gaps stay missing.

             Ratios to All Beat Count are still emitted where package A is present
             (rate-independent burden), at that package's ~50% coverage.
categorical  Rhythm Status / Ectopic Status. Opaque Philips codes (63012-63021,
             63051-63062) with no published codebook, so raw IDs are never emitted -
             the explanation layer could not name them. Encoded as INSTABILITY:
             fraction of the window in the modal code, and number of code changes.
quality      Poor Signal -> window mean, as a data-quality covariate.

Writes: <EWS_DIR>/ecg_X.npy, ecg_cols.parquet  (row-aligned to grid.parquet)
"""
import os, re, time, warnings
from pathlib import Path
import math
from datetime import datetime
import numpy as np, pandas as pd, wfdb

warnings.filterwarnings("ignore")
HERE = Path(__file__).parent
SCR = Path(os.environ.get("EWS_DIR") or HERE)
MIRROR = Path(os.environ.get("MIMIC3_WFDB_DIR") or "~/!Developing_Code/Datasets/mimic3wdb-matched").expanduser()
LOOKBACK_H = 24.0
HOR = [("h1", 60), ("h4", 240), ("h12", 720), ("h24", 1440)]

norm = lambda s: re.sub(r"[\s\-]+", "", str(s).strip()).upper()
CONT = {"STV": "ST_V", "STIII": "ST_III", "STII": "ST_II", "STI": "ST_I",
        "HRVARIABILITY": "HRV", "PNN50PERCENT": "PNN50",
        "IRREGULARHRPERCENT": "IRREGHR", "PVCRATEPERMINUTE": "PVCRATE"}
COUNT = {"PVCCOUNT": "PVC_N", "SVPBCOUNT": "SVPB_N", "ECTOPICCOUNT": "ECT_N",
         "NORMALBEATCOUNT": "NORM_N", "ALLBEATCOUNT": "ALL_N"}
CATEG = {"RHYTHMSTATUS": "RHYTHM", "ECTOPICSTATUS": "ECTSTAT"}
QUAL = {"POORSIGNAL": "POORSIG"}
ALL = {**CONT, **COUNT, **CATEG, **QUAL}
# ratios are package-A only (numerator and denominator must share a package)
RATIOS = [("pvc_frac", "PVC_N"), ("svpb_frac", "SVPB_N"), ("norm_frac", "NORM_N")]
# harmonised per-minute rates spanning BOTH packages
DERIV = ["PVC_PM", "ECT_PM"]
CONT_STATS = ("mean", "min", "max", "std", "last", "delta")

t0 = time.time()
say = lambda *a: print(*a, f"({time.time()-t0:.0f}s)", flush=True)

G = pd.read_parquet(SCR / "grid.parquet").reset_index(drop=True)
recs = pd.read_parquet(SCR / "full_records.parquet")
say(f"grid {len(G):,} rows, {G.icustay_id.nunique()} stays")

CONT_CHANS = list(CONT.values()) + DERIV
CONT_ALL = CONT_CHANS + [r for r, _ in RATIOS]
names = [f"{c}_{w}_{s}" for c in CONT_ALL for w, _ in HOR for s in CONT_STATS]
names += [f"{c}_{w}_{s}" for c in CATEG.values() for w, _ in HOR
          for s in ("modal_frac", "n_changes")]
names += [f"{c}_{w}_mean" for c in QUAL.values() for w, _ in HOR]
M = np.full((len(G), len(names)), np.nan, dtype=np.float32)
col = {n: i for i, n in enumerate(names)}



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
    """All numerics records of one stay -> minute-indexed frame of ECG-analytic channels.

    Continuous/count channels are averaged where records overlap; CATEGORICAL codes are
    never averaged (the mean of two Philips codes is not a code) - first non-null wins.
    """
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
        keep = [(i, ALL[norm(n)]) for i, n in enumerate(rec.sig_name) if norm(n) in ALL]
        if not keep:
            continue
        sig = rec.p_signal.astype("float32")
        per = max(1, int(round(rec.fs * 60)))
        n = (rec.sig_len // per) * per
        if n == 0:
            continue
        blk = sig[:n].reshape(-1, per, rec.n_sig)
        # categorical channels: take the FIRST sample of the minute, never the mean
        cat_cols = {c for c in CATEG.values()}
        arr = np.nanmean(blk, axis=1)
        firstv = blk[:, 0, :]
        cols = {}
        for i, cname in keep:
            cols[cname] = firstv[:, i] if cname in cat_cols else arr[:, i]
        # Ectopic Count is event-triggered: absent minute = no ectopics. Zero-fill it,
        # but only where a dense companion channel shows the monitor was reporting.
        if "ECT_N" in cols:
            dense = None
            for comp in ("PVCRATE", "ALL_N", "HRV"):
                if comp in cols and np.isfinite(cols[comp]).any():
                    dense = np.isfinite(cols[comp]); break
            if dense is not None:
                e = cols["ECT_N"].copy()
                e[dense & ~np.isfinite(e)] = 0.0
                cols["ECT_N"] = e
        df = pd.DataFrame(cols)
        df.index = np.arange(len(df)) + first_minute(rec, r)
        parts.append(df)
    if not parts:
        return None
    cat = pd.concat(parts)
    num = [c for c in cat.columns if c not in CATEG.values()]
    out = cat.groupby(level=0)[num].mean() if num else None
    cc = [c for c in cat.columns if c in CATEG.values()]
    if cc:
        first = cat.groupby(level=0)[cc].first()
        out = first if out is None else out.join(first, how="outer")
    return out.sort_index() if out is not None else None


by_stay = {s: g for s, g in recs.groupby("icustay_id")}
grid_rows = G.groupby("icustay_id").indices
done = 0
for stay, rows in grid_rows.items():
    grp = by_stay.get(stay)
    if grp is None:
        continue
    m = minutes_for_stay(grp)
    if m is None or m.empty:
        continue
    # harmonise the two packages into per-minute rates (units verified equivalent)
    pvc = m["PVC_N"] if "PVC_N" in m else None
    rate = m["PVCRATE"] if "PVCRATE" in m else None
    if pvc is not None and rate is not None:
        m["PVC_PM"] = pvc.combine_first(rate)
    elif pvc is not None:
        m["PVC_PM"] = pvc
    elif rate is not None:
        m["PVC_PM"] = rate
    if "ECT_N" in m:
        m["ECT_PM"] = m["ECT_N"]
    elif "PVC_N" in m and "SVPB_N" in m:
        m["ECT_PM"] = m["PVC_N"].fillna(0) + m["SVPB_N"].fillna(0)
    allbeat = m["ALL_N"].to_numpy(np.float32) if "ALL_N" in m else None
    for ridx in rows:
        t_min = int(round(G.t_h.iat[ridx] * 60))
        for wname, W in HOR:
            # Minutes t-W .. t-1 (.loc is inclusive). Minute t, [t, t+1), lies after the
            # edge of the window assessed at t; it was read until 2026-09-29 (build_raw.py).
            w = m.loc[max(0, t_min - W): t_min - 1]
            if w.empty:
                continue
            ab = w["ALL_N"].to_numpy(np.float64) if "ALL_N" in w else None
            for dst in CONT_CHANS:
                if dst not in w:
                    continue
                s = w[dst].to_numpy(np.float64); s = s[np.isfinite(s)]
                if s.size == 0:
                    continue
                b = col[f"{dst}_{wname}_mean"]
                M[ridx, b:b + 6] = (s.mean(), s.min(), s.max(),
                                    s.std() if s.size > 1 else np.nan,
                                    s[-1], s[-1] - s[0])
            if ab is not None and np.isfinite(ab).any():
                for rname, cname in RATIOS:
                    if cname not in w:
                        continue
                    num = w[cname].to_numpy(np.float64)
                    ok = np.isfinite(num) & np.isfinite(ab) & (ab > 0)
                    if not ok.any():
                        continue
                    s = num[ok] / ab[ok]
                    b = col[f"{rname}_{wname}_mean"]
                    M[ridx, b:b + 6] = (s.mean(), s.min(), s.max(),
                                        s.std() if s.size > 1 else np.nan,
                                        s[-1], s[-1] - s[0])
            for dst in CATEG.values():
                if dst not in w:
                    continue
                s = w[dst].to_numpy(np.float64); s = s[np.isfinite(s)]
                if s.size == 0:
                    continue
                vals, cnts = np.unique(s, return_counts=True)
                M[ridx, col[f"{dst}_{wname}_modal_frac"]] = cnts.max() / s.size
                M[ridx, col[f"{dst}_{wname}_n_changes"]] = int((np.diff(s) != 0).sum())
            for dst in QUAL.values():
                if dst not in w:
                    continue
                s = w[dst].to_numpy(np.float64); s = s[np.isfinite(s)]
                if s.size:
                    M[ridx, col[f"{dst}_{wname}_mean"]] = s.mean()
    done += 1
    if done % 100 == 0:
        say(f"  {done} stays")

M[~np.isfinite(M)] = np.nan
np.save(SCR / "ecg_X.npy", M)
pd.Series(names).to_frame("feature").to_parquet(SCR / "ecg_cols.parquet")
say(f"wrote ecg_X.npy {M.shape} ({len(names)} features), non-NaN {np.isfinite(M).mean()*100:.1f}%")
grp = {}
for c in CONT_ALL + list(CATEG.values()) + list(QUAL.values()):
    k = [i for n, i in col.items() if n.startswith(c + "_h24")]
    if k:
        grp[c] = round(100 * np.isfinite(M[:, k]).any(1).mean(), 1)
print("\nrow coverage per channel (24 h window, %):")
print(pd.Series(grp).sort_values(ascending=False).to_string())
