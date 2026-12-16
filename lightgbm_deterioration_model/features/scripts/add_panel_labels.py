"""Add the five evaluation-panel labels to grid.parquet, next to arf/shk/mort.

Usage: add_panel_labels.py

Onsets come from cohort/panel_onsets.parquet (tools/build_panel_labels.py, which holds every
definition). Grid contract, identical to build_grid.py:
  onset tasks  row (stay, t) positive when onset in (t, t+H]; rows at t >= onset are NaN
               (the stay has left the task); a stay with onset <= 4 h therefore never enters.
  aki24        stays with baseline creatinine > 4 mg/dL are NaN throughout (YAIB exclusion 8).
  death48      positive when t < death <= t+48 (in-hospital deathtime, may fall after ICU
               discharge); the grid already ends at min(LOS, death).
Row order is untouched, so every feature matrix aligned to grid.parquet stays aligned.
The pre-panel grid is kept as grid_before_panel.parquet.
"""
import os, shutil
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).parent
SCR = Path(os.environ.get("EWS_DIR") or HERE.parent / "work3000")
# vaso6 (FIDDLE's five pressors) is a legacy column from the first panel build and is kept
# as-is; vasoino6 is the amended task 2 (+ dobutamine, milrinone), from the rebuilt vaso_h.
TASKS = {"vent6": ("vent_h", 6), "vasoino6": ("vaso_h", 6), "sep24": ("sepsis_h", 24),
         "aki24": ("aki_h", 24), "death48": ("death_h", 48)}

G = pd.read_parquet(SCR / "grid.parquet").reset_index(drop=True)
if not (SCR / "grid_before_panel.parquet").exists():
    shutil.copy2(SCR / "grid.parquet", SCR / "grid_before_panel.parquet")
P = pd.read_parquet(HERE.parent / "cohort" / "panel_onsets.parquet").set_index("icustay_id")
assert G.icustay_id.isin(P.index).all(), "grid stay missing from panel_onsets"
t = G.t_h.values
previous = {k: G[k].to_numpy(copy=True) for k in TASKS if k in G}
for key, (col, H) in TASKS.items():
    on = G.icustay_id.map(P[col]).values
    if key == "death48":
        y = np.where(np.isnan(on), 0.0, ((t < on) & (on <= t + H)).astype(float))
    else:
        y = np.where(np.isnan(on), 0.0, np.where(t >= on, np.nan, (on <= t + H).astype(float)))
    if key == "aki24":
        y[G.icustay_id.map(P.baseline_creat).values > 4] = np.nan
    G[key] = y

# --- checks -------------------------------------------------------------------------
for k, old in previous.items():                      # a rebuild must not move existing labels
    assert np.array_equal(old, G[k].to_numpy(), equal_nan=True), f"{k} changed on rebuild"
print(f"unchanged on rebuild: {sorted(previous)}")
stays = P.loc[G.icustay_id.unique()]
# build_grid.py skips hours whose 24 h monitor window is empty, so a stay's first grid hour
# can be later than 4 h. A stay enters a task iff its onset is after ITS first grid hour.
first_t = G.groupby("icustay_id").t_h.min().reindex(stays.index)
print(f"stays whose grid starts after 4 h: {(first_t > 4).sum()}")
for key, (col, H) in TASKS.items():
    s = G[key].notna()
    elig = G.loc[s, "icustay_id"].nunique()
    if key == "death48":
        want = len(stays)
    else:
        ok = stays[col].isna() | (stays[col] > first_t)
        late = int(((stays[col] > 4) & (stays[col] <= first_t)).sum())
        if key == "aki24":
            ok &= ~(stays.baseline_creat > 4)
        want = int(ok.sum())
        if late:
            print(f"  {key}: {late} stay(s) with onset after 4 h but before their first grid hour - not eligible")
    assert elig == want, f"{key}: {elig} eligible stays on the grid vs {want} from onsets"
# vaso6 uses FIDDLE's five drugs, as Shock_4h does: the eligible stays must be identical.
# Both columns exist only in the n=3,000 grid; the full-cohort grid has neither FIDDLE labels
# nor the legacy pressor-only task, so the cross-check is skipped there rather than crashing.
if "vaso6" in G and "shk" in G and G.shk.notna().any():
    same = set(G.loc[G.vaso6.notna(), "icustay_id"]) == set(G.loc[G.shk.notna(), "icustay_id"])
    print(f"legacy vaso6 eligible stays identical to FIDDLE shk: {same}")
else:
    print("no legacy vaso6/FIDDLE shk columns in this grid - cross-check skipped")
if "vaso6" in G:
    a6, v6 = G.loc[G.vaso6.notna(), "icustay_id"].unique(), G.loc[G.vasoino6.notna(), "icustay_id"].unique()
    print(f"vasoino6 vs legacy vaso6: eligible stays {len(v6)} vs {len(a6)}, "
          f"ever positive {int(G.groupby('icustay_id').vasoino6.max().sum())} vs {int(G.groupby('icustay_id').vaso6.max().sum())}")

tmp = SCR / "grid.parquet.tmp"
G.to_parquet(tmp); os.replace(tmp, SCR / "grid.parquet")   # atomic: running jobs read this file
rows = []
for key, (col, H) in TASKS.items():
    s = G[G[key].notna()]
    ever = s.groupby("icustay_id")[key].max()
    rows.append(dict(task=key, horizon_h=H, stays=len(ever), patients=s.subject_id.nunique(),
                     stays_ever_positive=int(ever.sum()), stay_prev_pct=round(ever.mean() * 100, 1),
                     patient_hours=len(s), hour_prev_pct=round(s[key].mean() * 100, 2)))
R = pd.DataFrame(rows)
R.to_csv(HERE.parent / "results" / "panel_label_counts_grid3000.csv", index=False)
print(R.to_string(index=False))
print(f"wrote grid.parquet with {len(TASKS)} panel columns; rows {len(G):,} unchanged")
