"""CHARTEVENTS block: temperature, ventilator MEASUREMENTS, O2 therapy, S/F ratio.

Why this exists
---------------
The waveform numerics carry no temperature (`Tblood` 1.6%) and no respiratory
channels beyond impedance RESP. MIMIC-III does. The cohort is 100% MetaVision,
so only MetaVision itemids are mapped.

Information boundary
--------------------
CHARTEVENTS has `storetime`; LABEVENTS does not. A value is usable at grid time t
only once it has been FILED, so the as-of key is GREATEST(charttime, storetime) and
the window membership key is charttime. Both conditions are enforced:

    usable at t   <=>   avail_h <= t   AND   t-24h < chart_h <= t

No measurement-count features (consistent with the existing rule that a measurement's
existence is clinician-worry read through missingness). `*_age_h` is the same class of
feature - it is emitted so it can be ABLATED, not because it is provenance-clean.

Caveat that must travel with these features
-------------------------------------------
Ventilator measurements only exist once a patient is ventilated. They are circular for
`vent6`, and for every other task their presence encodes "is intubated".
FiO2/O2 flow/PEEP set are clinician-set and are included by explicit decision
(2026-09-16) as therapy CONTEXT for interpreting physiology, not as physiology.

Writes: <EWS_DIR>/chartvitals_X.npy, chartvitals_cols.parquet
"""
import os, time
from pathlib import Path
import numpy as np, pandas as pd, duckdb

HERE = Path(__file__).parent
SCR = Path(os.environ.get("EWS_DIR") or HERE)
PARQ = Path(os.environ.get("MIMIC3_PARQUET_DIR") or "~/!Developing_Code/Datasets/mimic-iii_parquet").expanduser()
LOOKBACK_H = 24.0

# Item mapping cross-checked against ricu's concept-dict.json (the dictionary this
# project's YAIB cohort path already uses) and MIMIC_Extract's itemid_to_variable_map.
# Two DELIBERATE deviations from ricu, both documented in PLAN_EWS_WAVEFORM.md:
#   * ricu's `temp` includes 224027 "Skin Temperature" (category: Skin - Assessment) -
#     that is a nursing warm/cool assessment, not core temperature. EXCLUDED here.
#   * ricu clamps temp to 32-42 C. We use 30-42: targeted temperature management (33 C)
#     and accidental hypothermia are exactly the predictive extremes, not artefacts.
# ricu's `etco2` maps to [1817, 228640] - both verified EMPTY in this database, which
# independently confirms the capnography negative is not a mapping error.
# MetaVision only otherwise - the cohort has no CareVue stays.
TEMP_F, TEMP_C = 223761, 223762
ITEMS = {
    224685: "tv_obs",      224686: "tv_spont",   224687: "minute_vol",
    224689: "rr_spont",    224690: "rr_total",   224695: "peak_insp_press",
    224696: "plateau_press", 224697: "mean_airway_press", 224700: "total_peep",
    220339: "peep_set",    224684: "tv_set",     224688: "rr_set", 224701: "psv_level",
    223835: "fio2",        223834: "o2_flow",    227287: "o2_flow_extra",
    3420:   "fio2",        # CareVue FIO2 (ricu); zero rows in this cohort, kept for portability
    TEMP_F: "temp_f",      TEMP_C: "temp_c",
}
# physiologic ranges; outside -> missing (same rule as the waveform channels)
RANGE = {
    "tv_obs": (10, 3000), "tv_spont": (10, 3000), "minute_vol": (0.1, 60),
    "rr_spont": (0, 80), "rr_total": (0, 80), "peak_insp_press": (0, 100),
    "plateau_press": (0, 100), "mean_airway_press": (0, 60), "total_peep": (0, 50),
    "peep_set": (0, 50), "tv_set": (10, 3000), "rr_set": (0, 80), "psv_level": (0, 60),
    "fio2": (21, 100), "o2_flow": (0, 80), "o2_flow_extra": (0, 80), "temp_c": (30, 42),
}
STATS = ("last", "age_h", "min24", "max24", "mean24", "delta24")

t0 = time.time()
say = lambda *a: print(*a, f"({time.time()-t0:.0f}s)", flush=True)

G = pd.read_parquet(SCR / "grid.parquet").reset_index(drop=True)
spo2 = G["SPO2_last"].to_numpy(dtype=np.float32) if "SPO2_last" in G else np.full(len(G), np.nan, np.float32)
coh = pd.read_parquet(SCR / "cohort_cont_selected.parquet")[["icustay_id", "intime"]]
coh["intime"] = pd.to_datetime(coh.intime)
stays = G.icustay_id.unique()
say(f"grid {len(G):,} rows, {len(stays)} stays")

con = duckdb.connect(); con.execute("PRAGMA threads=3"); con.execute("PRAGMA memory_limit='3GB'")
con.execute("CREATE TABLE s AS SELECT unnest($1::BIGINT[]) AS icustay_id", [list(map(int, stays))])
ev = con.execute(f"""
SELECT icustay_id, itemid, charttime, storetime, valuenum
FROM read_parquet('{PARQ}/CHARTEVENTS.parquet')
WHERE itemid IN ({','.join(map(str, ITEMS))})
  AND icustay_id IN (SELECT icustay_id FROM s)
  AND valuenum IS NOT NULL
  AND (error IS NULL OR error = 0)
""").fetchdf()
say(f"pulled {len(ev):,} chart events")

ev["charttime"] = pd.to_datetime(ev.charttime)
ev["storetime"] = pd.to_datetime(ev.storetime).fillna(ev.charttime)   # missing storetime -> charttime
ev = ev.merge(coh, on="icustay_id", how="inner")
ev["chart_h"] = (ev.charttime - ev.intime).dt.total_seconds() / 3600.0
ev["avail_h"] = (ev[["charttime", "storetime"]].max(axis=1) - ev.intime).dt.total_seconds() / 3600.0
ev["name"] = ev.itemid.map(ITEMS)

# Fahrenheit -> Celsius, then fold into one temp_c channel
m = ev.name.eq("temp_f")
ev.loc[m, "valuenum"] = (ev.loc[m, "valuenum"] - 32.0) * 5.0 / 9.0
ev.loc[m, "name"] = "temp_c"
# FiO2 given as a fraction in some rows
m = ev.name.eq("fio2") & ev.valuenum.between(0.21, 1.0)
ev.loc[m, "valuenum"] = ev.loc[m, "valuenum"] * 100.0
for nm, (lo, hi) in RANGE.items():
    m = ev.name.eq(nm) & ~ev.valuenum.between(lo, hi)
    ev.loc[m, "valuenum"] = np.nan
ev = ev.dropna(subset=["valuenum"])
say(f"{len(ev):,} events survive range filtering; channels: {ev.name.nunique()}")

CHANS = sorted(ev.name.unique())
names = [f"{c}_{s}" for c in CHANS for s in STATS]
M = np.full((len(G), len(names)), np.nan, dtype=np.float32)
cidx = {c: i for i, c in enumerate(CHANS)}

grid_by_stay = G.groupby("icustay_id").indices
ev_sorted = ev.sort_values(["icustay_id", "name", "chart_h"], kind="mergesort")
done = 0
for (stay, chan), g in ev_sorted.groupby(["icustay_id", "name"], sort=False):
    rows = grid_by_stay.get(stay)
    if rows is None:
        continue
    t = G.t_h.values[rows]                                   # (nr,)
    ch = g.chart_h.to_numpy(np.float64)                      # (ne,) sorted
    av = g.avail_h.to_numpy(np.float64)
    vv = g.valuenum.to_numpy(np.float64)
    # usable[i, j] : event j is filed by t_i and its charttime lies in the window
    usable = (av[None, :] <= t[:, None]) & (ch[None, :] <= t[:, None]) & \
             (ch[None, :] > t[:, None] - LOOKBACK_H)
    any_ = usable.any(1)
    if not any_.any():
        continue
    base = cidx[chan] * len(STATS)
    V = np.where(usable, vv[None, :], np.nan)
    with np.errstate(all="ignore"):
        M[rows, base + 2] = np.nanmin(V, 1)
        M[rows, base + 3] = np.nanmax(V, 1)
        M[rows, base + 4] = np.nanmean(V, 1)
    # last = largest charttime among usable; first = smallest (ch is sorted ascending)
    li = np.where(any_, usable.shape[1] - 1 - usable[:, ::-1].argmax(1), 0)
    fi = np.where(any_, usable.argmax(1), 0)
    last = np.where(any_, vv[li], np.nan)
    first = np.where(any_, vv[fi], np.nan)
    M[rows, base + 0] = last
    M[rows, base + 1] = np.where(any_, t - ch[li], np.nan)
    M[rows, base + 5] = last - first
    done += 1
    if done % 2000 == 0:
        say(f"  {done} stay-channel blocks")

# S/F ratio = ricu's `safi` concept (which ricu defines as derived, with no itemids).
# The interpretive pairing that motivated including FiO2 at all.
if "fio2" in cidx:
    fio2_last = M[:, cidx["fio2"] * len(STATS)]
    with np.errstate(all="ignore"):
        sf = np.where(fio2_last > 0, spo2 / (fio2_last / 100.0), np.nan)
    M = np.column_stack([M, sf.astype(np.float32)])
    names.append("safi")

M[~np.isfinite(M)] = np.nan
np.save(SCR / "chartvitals_X.npy", M)
pd.Series(names).to_frame("feature").to_parquet(SCR / "chartvitals_cols.parquet")
cov = pd.Series({c: 100 * np.isfinite(M[:, cidx[c] * len(STATS)]).mean() for c in CHANS})
say(f"wrote chartvitals_X.npy {M.shape}")
print("\nrow coverage of each channel's carried-forward value (%):")
print(cov.sort_values(ascending=False).round(1).to_string())
