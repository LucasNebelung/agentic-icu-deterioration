"""Static features on the continuous grid: YAIB's four (age, sex, height, weight) plus BMI.

Usage: build_static.py

age     at ICU admission, from PATIENTS.dob. MIMIC-III shifts the DOB of patients over 89
        so their computed age is ~300; those are set to 91.4, the documented median of
        the shifted group.
sex     1 = male, 0 = female.
weight  kg, the last value VISIBLE at t: max(charttime, storetime) <= t. Admission weight
        (226512 kg, 226531 lbs) and daily weight (224639). Not a 24 h window - weight is
        a property of the patient, and eCART carries it forward indefinitely too.
height  cm, same as-of rule: 226730 cm, 226707 inches.
bmi     weight / height^2 where both are visible.
Values outside 20-300 kg or 120-230 cm are treated as charting errors (NaN). The cohort
is MetaVision-only apart from one stay, so the CareVue itemids are not used.
Nothing here is a time or a count: hours since hospital admission and prior-ICU flags
(both in eCART) are deliberately left out, the first because it is the clock again.
"""
import os
from pathlib import Path
import duckdb, numpy as np, pandas as pd

HERE = Path(__file__).parent
SCR = Path(os.environ.get("EWS_DIR") or HERE.parent / "work3000")
PARQ = (os.environ.get("MIMIC3_PARQUET_DIR") or os.path.expanduser("~/!Developing_Code/Datasets/mimic-iii_parquet"))
WEIGHT = {226512: 1.0, 226531: 1 / 2.20462, 224639: 1.0}
HEIGHT = {226730: 1.0, 226707: 2.54}
COLS = ["age", "sex_male", "weight_kg", "height_cm", "bmi"]

G = pd.read_parquet(SCR / "grid.parquet", columns=["icustay_id", "subject_id", "t_h"]).reset_index(drop=True)
coh = pd.read_parquet(SCR / "cohort_cont_selected.parquet")[["icustay_id", "subject_id", "intime"]]
pat = pd.read_parquet(f"{PARQ}/PATIENTS.parquet")[["subject_id", "gender", "dob"]]
coh = coh.merge(pat, on="subject_id", how="left")
assert coh.gender.notna().all() and coh.dob.notna().all()
# year-based difference avoids int64 nanosecond overflow on the shifted ~300-year DOBs
age = (coh.intime.dt.year - pd.to_datetime(coh.dob).dt.year
       - ((coh.intime.dt.month * 100 + coh.intime.dt.day)
          < (pd.to_datetime(coh.dob).dt.month * 100 + pd.to_datetime(coh.dob).dt.day)).astype(int))
coh["age"] = np.where(age > 89, 91.4, age).astype(float)
coh["sex_male"] = (coh.gender == "M").astype(float)

con = duckdb.connect(); con.execute("SET memory_limit='6GB'"); con.register("coh", coh[["icustay_id", "intime"]])
ids = ",".join(map(str, list(WEIGHT) + list(HEIGHT)))
E = con.sql(f"""
    SELECT ch.icustay_id, ch.itemid, ch.valuenum,
           (epoch(greatest(ch.charttime, coalesce(ch.storetime, ch.charttime))) - epoch(coh.intime)) / 3600.0 AS avail_h
    FROM '{PARQ}/CHARTEVENTS.parquet' ch JOIN coh ON ch.icustay_id = coh.icustay_id
    WHERE ch.itemid IN ({ids}) AND ch.valuenum IS NOT NULL""").df()
E["kind"] = np.where(E.itemid.isin(list(WEIGHT)), "weight", "height")
E["value"] = E.valuenum * E.itemid.map({**WEIGHT, **HEIGHT})
lo_hi = {"weight": (20, 300), "height": (120, 230)}
E = E[[lo_hi[k][0] <= v <= lo_hi[k][1] for k, v in zip(E.kind, E.value)]]
print(f"{len(E):,} weight/height entries for {E.icustay_id.nunique()} stays", flush=True)

X = np.full((len(G), len(COLS)), np.nan, dtype=np.float32)
m = G[["icustay_id"]].merge(coh[["icustay_id", "age", "sex_male"]], on="icustay_id", how="left")
X[:, 0], X[:, 1] = m.age.values, m.sex_male.values

code = {s: i for i, s in enumerate(G.icustay_id.unique())}
SPAN = 1e6
gkey = G.icustay_id.map(code).values * SPAN + G.t_h.values
for ci, kind in ((2, "weight"), (3, "height")):
    e = E[(E.kind == kind) & E.icustay_id.isin(code)]
    if e.empty:          # no stay in this work dir charted it (one-stay runs): stays NaN
        continue
    ecode = e.icustay_id.map(code).values
    ekey = ecode * SPAN + e.avail_h.values
    o = np.argsort(ekey, kind="stable"); ekey, v, ecode = ekey[o], e.value.values[o], ecode[o]
    hi = np.searchsorted(ekey, gkey, side="right")                  # last visible at or before t
    # Compare stay codes directly. Flooring the key breaks on entries stamped before ICU
    # admission (negative avail_h), which floor into the previous stay's block.
    gcode = G.icustay_id.map(code).values
    same = (hi > 0) & (ecode[np.maximum(hi - 1, 0)] == gcode)
    X[same, ci] = v[hi[same] - 1]
with np.errstate(invalid="ignore", divide="ignore"):
    X[:, 4] = X[:, 2] / (X[:, 3] / 100.0) ** 2

# Self-check: brute force on random rows.
rng = np.random.default_rng(0); Eg = {s: g for s, g in E.groupby("icustay_id")}; bad = 0
for r in rng.choice(len(G), min(400, len(G)), replace=False):
    s, t = G.icustay_id.iat[r], G.t_h.iat[r]; g = Eg.get(s)
    for ci, kind in ((2, "weight"), (3, "height")):
        w = (g[(g.kind == kind) & (g.avail_h <= t)].sort_values("avail_h", kind="stable")
             if g is not None else pd.DataFrame(columns=["value", "avail_h"]))
        got = X[r, ci]
        if len(w) == 0:
            bad += not np.isnan(got); continue
        tied = w.value[w.avail_h == w.avail_h.iloc[-1]].values
        bad += not np.isclose(tied, got, rtol=1e-5).any()
assert bad == 0, f"{bad} brute-force mismatches"
print(f"self-check: {min(400, len(G))} random rows match a brute-force as-of lookup", flush=True)

np.save(SCR / "static_X.npy", X)
pd.Series(COLS).to_frame("feature").to_parquet(SCR / "static_cols.parquet")
per_stay = pd.DataFrame(X, columns=COLS).assign(s=G.icustay_id.values)
print(f"wrote static_X.npy {X.shape}")
print("  rows with value:", {c: f"{np.isfinite(X[:, i]).mean()*100:.1f}%" for i, c in enumerate(COLS)})
print(f"  age median {np.nanmedian(coh.age):.0f} (>89: {(age > 89).sum()} stays), male {coh.sex_male.mean()*100:.1f}%, "
      f"weight median {np.nanmedian(X[:, 2]):.1f} kg, height median {np.nanmedian(X[:, 3]):.0f} cm, "
      f"BMI median {np.nanmedian(X[:, 4]):.1f}")
