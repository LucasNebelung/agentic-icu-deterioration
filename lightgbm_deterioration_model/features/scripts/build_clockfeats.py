"""Time-aspect features for the clock ablation.

    EWS_DIR=../work3000 ../../.venv-wfdb/bin/python build_clockfeats.py

Writes `clockfeat_X.npy` (grid rows x 5) and `clockfeat_cols.parquet` (the clock
features; input set `circews_r1h+clockfeat` of the development sweeps).

Columns, and why each one is allowed:
  t_h            hours since ICU admission. The thing B0 deliberately omits.
  log1p(t_h)     the same, compressed, since risk changes fast early and slowly later.
  tod_sin/cos    hour of the wall clock (circadian rhythm, staffing, ward round).
  is_night       22:00-06:59, the same information as a hard flag.

Length of stay is NOT a feature: it is only known once the stay has ended, so
including it would leak the outcome.
"""
import os
from pathlib import Path
import numpy as np, pandas as pd

SCR = Path(os.environ.get("EWS_DIR") or Path(__file__).parent)
G = pd.read_parquet(SCR / "grid.parquet")[["icustay_id", "t_h"]].reset_index(drop=True)
coh = pd.read_parquet(SCR / "cohort_cont_selected.parquet")[["icustay_id", "intime"]]
d = G.merge(coh, on="icustay_id", how="left")
assert d.intime.notna().all(), "a grid stay has no intime"

wall = pd.to_datetime(d.intime) + pd.to_timedelta(d.t_h, unit="h")
hour = wall.dt.hour + wall.dt.minute / 60.0
X = np.column_stack([
    d.t_h.values,
    np.log1p(d.t_h.values),
    np.sin(2 * np.pi * hour / 24.0),
    np.cos(2 * np.pi * hour / 24.0),
    ((hour >= 22) | (hour < 7)).astype(float),
]).astype(np.float32)

np.save(SCR / "clockfeat_X.npy", X)
pd.DataFrame({"col": ["t_h", "log1p_t_h", "tod_sin", "tod_cos", "is_night"]}).to_parquet(
    SCR / "clockfeat_cols.parquet")
print(f"clockfeat_X.npy {X.shape}, t_h {X[:,0].min():.0f}-{X[:,0].max():.0f} h, "
      f"night rows {X[:,4].mean()*100:.1f}%")
