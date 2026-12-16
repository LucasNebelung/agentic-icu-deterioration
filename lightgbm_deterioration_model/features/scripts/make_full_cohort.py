"""Cohort + record tables for the FULL monitor cohort, in the shape build_grid.py expects.

Usage: make_full_cohort.py            (writes into $EWS_DIR, default work_full/)

build_grid.py was written for the n=3,000 draw and reads `cohort_cont_selected.parquet` +
`full_records.parquet`. This writes both for all 5,919 panel stays from the completed download:
  full_records.parquet          = cohort/full_records_panel_all.parquet (record x stay overlaps)
  cohort_cont_selected.parquet  = panel_onsets, with is_test from the panel `split` column and
                                  the FIDDLE label columns present but empty - the panel labels
                                  are added afterwards by add_panel_labels.py, and a NaN label
                                  makes build_grid emit NaN for arf/shk/mort rather than 0.
Nothing here touches work3000/.
"""
import argparse, os
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).parent
SCR = Path(os.environ.get("EWS_DIR") or HERE.parent / "work_full")
COHORT = HERE.parent / "cohort"
SCR.mkdir(parents=True, exist_ok=True)

# 2026-09-25: panel_onsets grew from 5,919 FIDDLE-rooted stays to 6,452 (every MetaVision
# stay with a monitor record). work_full stays the 5,919-stay build its results came from;
# the 533 new stays go to their own work dir:
#   EWS_DIR=work_add make_full_cohort.py --records full_records_panel_mv.parquet --skip-built work_full
ap = argparse.ArgumentParser()
ap.add_argument("--records", default="full_records_panel_all.parquet", help="file in cohort/")
ap.add_argument("--skip-built", type=Path, help="work dir whose stays are left out")
a = ap.parse_args()

rec = pd.read_parquet(COHORT / a.records)
panel = pd.read_parquet(COHORT / "panel_onsets.parquet")
if a.skip_built:
    built = pd.read_parquet(a.skip_built / "cohort_cont_selected.parquet", columns=["icustay_id"])
    panel = panel[~panel.icustay_id.isin(built.icustay_id)]
    rec = rec[rec.icustay_id.isin(panel.icustay_id)]
c = panel[["icustay_id", "subject_id", "intime", "los_h", "split"]].copy()
c["is_test"] = (c.split == "test").astype(int)
for col in ("arf_lab", "arf_onset", "shk_lab", "shk_onset", "mort_lab"):
    c[col] = np.nan                                   # FIDDLE labels are not rebuilt here
c.drop(columns=["split"]).to_parquet(SCR / "cohort_cont_selected.parquet")
rec.to_parquet(SCR / "full_records.parquet")
print(f"cohort {len(c):,} stays / {c.subject_id.nunique():,} patients; "
      f"records {len(rec):,} rows over {rec.icustay_id.nunique():,} stays "
      f"({rec.MB.sum()/1000:.1f} GB of numerics)")
print(f"test stays: {int(c.is_test.sum()):,} | wrote -> {SCR}")
