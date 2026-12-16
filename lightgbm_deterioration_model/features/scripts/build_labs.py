"""Lab features on the continuous grid: YAIB's 37 lab concepts (43 MIMIC-III itemids).

Usage: build_labs.py <chart|lag|avail>
  chart  a result is visible at its charttime, the specimen draw - YAIB's convention.
  lag    visible at charttime + that item's median charttime->storetime lag, measured
         on MIMIC-IV 3.1 ICU stays (cohort/lab_lag_minutes_mimiciv.parquet). MIMIC-III
         LABEVENTS has no storetime; the same hospital's later release is the closest
         defensible estimate of when a clinician could have seen the number.
  avail  the rule the blinded agent and the physician console read by
         (the planning note PLAN_AVAILABILITY.md, mimic_fetch._lab_rows): a result MetaVision copied
         into the ICU chart is on the record's clock and visible at the copy's storetime, its
         real result time (mimic_availability.lab_result_times, ~64 % of rows); any other
         row is first moved onto the record's clock (lab_clock_shift: LABEVENTS runs 60 min
         behind in summer, mimic-code #784) and visible at draw + lab_delay_by_name, looked
         up by "Label (Fluid)" as both readers do. Median by default;
         MIRA_AVAILABILITY_QUANTILE=p90 (only labs without a copy) writes labs_avail_p90_*.

Per grid row (stay, t), for each concept, over results visible in [t-24h, t]: last,
min, max, mean. The same trailing 24 h as the monitor features, but not clipped at ICU
admission - labs drawn earlier in the same hospital admission are on the chart.
No counts and no time-since-last: measurement intensity stays out on provenance grounds,
exactly as for the monitor features. Itemids of one concept (chemistry analyser vs blood
gas analyser) are merged. Rows and order are grid.parquet's, so the matrix lines up with
circews_X.npy / raw_X.npy.
"""
import os, sys
from pathlib import Path
import duckdb, numpy as np, pandas as pd

MODE = sys.argv[1]
assert MODE in ("chart", "lag", "avail"), "usage: build_labs.py <chart|lag|avail>"
HERE = Path(__file__).parent
SCR = Path(os.environ.get("EWS_DIR") or HERE.parent / "work3000")
COHORT = HERE.parent / "cohort"
PARQ = (os.environ.get("MIMIC3_PARQUET_DIR") or os.path.expanduser("~/!Developing_Code/Datasets/mimic-iii_parquet"))
WIN_H, STATS = 24.0, ("last", "min", "max", "mean")

YAIB = {"alb": [50862], "alp": [50863], "alt": [50861], "ast": [50878], "be": [50802],
        "bicar": [50882, 50803], "bili": [50885], "bili_dir": [50883], "bnd": [51144],
        "bun": [51006], "ca": [50893], "cai": [50808], "ck": [50910], "crea": [50912],
        "crp": [50889], "fgn": [51214], "glu": [50931, 50809], "hgb": [51222, 50811],
        "inr_pt": [51237], "k": [50971, 50822], "lact": [50813], "lymph": [51244],
        "mch": [51248], "mchc": [51249], "mcv": [51250], "methb": [50814], "mg": [50960],
        "na": [50983, 50824], "neut": [51256], "pco2": [50818], "ph": [50820],
        "phos": [50970], "plt": [51265], "po2": [50821], "ptt": [51275], "tnt": [51003],
        "wbc": [51301, 51300]}
ITEM2C = {i: c for c, ids in YAIB.items() for i in ids}
CONCEPTS = list(YAIB)

G = pd.read_parquet(SCR / "grid.parquet", columns=["icustay_id", "t_h"]).reset_index(drop=True)
coh = pd.read_parquet(SCR / "cohort_cont_selected.parquet")[["icustay_id", "subject_id", "intime"]]
ics = pd.read_parquet(f"{PARQ}/ICUSTAYS.parquet")[["icustay_id", "hadm_id"]]
coh = coh.merge(ics, on="icustay_id", how="left")
assert coh.hadm_id.notna().all() and coh.icustay_id.isin(G.icustay_id).sum() >= G.icustay_id.nunique()

con = duckdb.connect(); con.register("coh", coh)
ids = ",".join(map(str, ITEM2C))
L = con.sql(f"""
    SELECT coh.icustay_id, l.row_id, l.itemid, l.valuenum,
           (epoch(l.charttime) - epoch(coh.intime)) / 3600.0 AS chart_h
    FROM '{PARQ}/LABEVENTS.parquet' l
    JOIN coh ON l.subject_id = coh.subject_id AND l.hadm_id = coh.hadm_id
    WHERE l.itemid IN ({ids}) AND l.valuenum IS NOT NULL""").df()
L["concept"] = L.itemid.map(ITEM2C)
if MODE == "lag":
    lag = pd.read_parquet(COHORT / "lab_lag_minutes_mimiciv.parquet").set_index("itemid").p50
    missing = set(ITEM2C) - set(lag.index)
    assert not missing, f"no MIMIC-IV lag for itemids {missing}"
    L["avail_h"] = L.chart_h + L.itemid.map(lag) / 60.0
elif MODE == "avail":
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "mimic_availability", HERE.parents[2] / "agent" / "src" / "mimic_availability.py")
    availability = importlib.util.module_from_spec(spec); spec.loader.exec_module(availability)
    d_lab = pd.read_parquet(f"{PARQ}/D_LABITEMS.parquet")[["itemid", "label", "fluid"]]
    name = d_lab.set_index("itemid").apply(lambda r: f"{str(r.label).strip()} ({str(r.fluid).strip()})", axis=1)
    delay = {i: availability.lab_delay_by_name(name[i]) for i in ITEM2C}
    real = pd.read_parquet(availability.LAB_RESULTS_PATH, columns=["icustay_id", "row_id", "shift_min", "delay_min"],
                           filters=[("icustay_id", "in", sorted(L.icustay_id.unique().tolist()))])
    L = L.merge(real, on=["icustay_id", "row_id"], how="left", validate="many_to_one")
    clock = pd.concat([pd.Series(availability.lab_clock_shift(s, g.chart_h * 60), index=g.index)
                       for s, g in L.groupby("icustay_id")])
    shift = L.shift_min.astype(float).fillna(clock)
    L["chart_h"] = L.chart_h + shift / 60.0
    L["avail_h"] = L.chart_h + L.delay_min.fillna(L.itemid.map(delay)) / 60.0
    print(f"  result time from the MetaVision copy for {L.delay_min.notna().mean():.0%} of rows; "
          f"clock moved +60 min for {(shift == 60).mean():.0%}", flush=True)
    if availability.quantile() != "p50":
        MODE = f"avail_{availability.quantile()}"
    print(availability.describe(), flush=True)
else:
    L["avail_h"] = L.chart_h
print(f"{MODE}: {len(L):,} lab results for {L.icustay_id.nunique()} stays", flush=True)

# One sort key per (stay, time): stays are 1e6 h apart, far more than any stay's span,
# so a [t-24h, t] window found by searchsorted can never leak across stays.
code = {s: i for i, s in enumerate(G.icustay_id.unique())}
SPAN = 1e6
L = L[L.icustay_id.isin(code)]
gkey = G.icustay_id.map(code).values * SPAN + G.t_h.values
X = np.full((len(G), len(CONCEPTS) * len(STATS)), np.nan, dtype=np.float32)
cols = []
for ci, c in enumerate(CONCEPTS):
    e = L[L.concept == c]
    ekey = e.icustay_id.map(code).values * SPAN + e.avail_h.values
    o = np.argsort(ekey, kind="stable")
    ekey, v = ekey[o], e.valuenum.values[o].astype(np.float64)
    hi = np.searchsorted(ekey, gkey, side="right")              # visible at or before t
    lo = np.searchsorted(ekey, gkey - WIN_H, side="left")       # at or after t-24h
    has = hi > lo
    cs = np.concatenate([[0.0], np.cumsum(v)])
    vs = np.concatenate([v, [np.nan]])                          # sentinel: index len(v) is legal
    idx = np.empty(2 * len(gkey), dtype=np.int64)
    idx[0::2], idx[1::2] = np.minimum(lo, len(v)), np.minimum(hi, len(v))
    base = ci * len(STATS)
    if len(v):
        mn = np.minimum.reduceat(vs, idx)[0::2]; mx = np.maximum.reduceat(vs, idx)[0::2]
        X[has, base + 0] = v[hi[has] - 1]
        X[has, base + 1] = mn[has]
        X[has, base + 2] = mx[has]
        X[has, base + 3] = (cs[hi[has]] - cs[lo[has]]) / (hi[has] - lo[has])
    cols += [f"lab_{c}_{s}" for s in STATS]
    print(f"  {c:9s} {len(v):7,} results  rows with a value {has.mean()*100:5.1f}%", flush=True)

# Self-check against a brute-force window on random rows.
rng = np.random.default_rng(0)
Lg = {s: g for s, g in L.groupby("icustay_id")}
bad = 0
for r in rng.choice(len(G), 300, replace=False):
    s, t = G.icustay_id.iat[r], G.t_h.iat[r]
    g = Lg.get(s)
    for ci, c in enumerate(CONCEPTS):
        w = (g[(g.concept == c) & (g.avail_h >= t - WIN_H) & (g.avail_h <= t)].sort_values("avail_h", kind="stable")
             if g is not None else pd.DataFrame(columns=["valuenum"]))
        got = X[r, ci * 4: ci * 4 + 4]
        if len(w) == 0:
            bad += not np.isnan(got).all(); continue
        want = np.array([w.valuenum.iloc[-1], w.valuenum.min(), w.valuenum.max(), w.valuenum.mean()])
        # `last` among exact ties in avail_h is order-ambiguous; accept any tied value
        tied = w.valuenum[w.avail_h == w.avail_h.iloc[-1]].values
        ok = (np.allclose(got[1:], want[1:], rtol=1e-5, atol=1e-4)
              and np.isclose(tied, got[0], rtol=1e-5, atol=1e-4).any())
        bad += not ok
assert bad == 0, f"{bad} brute-force mismatches"
print("self-check: 300 random rows x 37 concepts match a brute-force window", flush=True)

np.save(SCR / f"labs_{MODE}_X.npy", X)
pd.Series(cols).to_frame("feature").to_parquet(SCR / f"labs_{MODE}_cols.parquet")
print(f"wrote labs_{MODE}_X.npy {X.shape}; rows with any lab {np.isfinite(X).any(1).mean()*100:.1f}%, "
      f"non-NaN {np.isfinite(X).mean()*100:.1f}%")
