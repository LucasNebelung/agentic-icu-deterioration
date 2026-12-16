"""Medication orders (PRESCRIPTIONS) for the physician console, by the agent's rule.

The blinded agent reads PRESCRIPTIONS in two tools: ``Background`` (every order on record)
and ``CurrentTherapy`` (orders still running). Until 2026-10-16 the console had no orders
at all - the payload carries none - so physicians did not see what the agent saw: on the
test windows a median of 15 ordered drugs, 9 of them never given as an ICU infusion
(subcutaneous heparin and insulin, aspirin, metoprolol, warfarin, clopidogrel, statins).

The rule is the agent's (``agent/src/mimic_fetch._prescription_window``):
``startdate`` is a date without a time, so an order is shown once its whole day lies
before the cutoff, reaching back to 24 h before ICU admission; it counts as running
while its ``enddate`` is not already past. Read straight from the parquet mirror the
agent reads, so nothing has to be rebuilt when a study is drawn.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pandas as pd

PARQUET = Path.home() / "!Developing_Code/Datasets/mimic-iii_parquet"
DAY_MIN = 1439          # the agent admits an order at startdate + 23:59
LOOKBACK_MIN = 1440     # ... from 24 h before ICU admission (tasked_clock)


@lru_cache(maxsize=256)
def intime(icustay_id):
    """``ICUSTAYS.intime``: t = 0 of every payload, on the shifted calendar the notes are
    written in. None when the stay or the mirror is not there."""
    if icustay_id is None or not (PARQUET / "ICUSTAYS.parquet").exists():
        return None
    import pyarrow.parquet as pq

    stay = pq.read_table(PARQUET / "ICUSTAYS.parquet", columns=["icustay_id", "intime"],
                         filters=[("icustay_id", "==", int(icustay_id))]).to_pandas()
    return None if stay.empty else pd.Timestamp(stay["intime"].iloc[0])


@lru_cache(maxsize=256)
def for_stay(hadm_id, icustay_id) -> pd.DataFrame:
    """This admission's orders with minutes after ICU admission: start (day), end (day)."""
    columns = ["drug", "dose", "route", "start_min", "end_min"]
    if hadm_id is None or icustay_id is None or not (PARQUET / "PRESCRIPTIONS.parquet").exists():
        return pd.DataFrame(columns=columns)
    import pyarrow.parquet as pq

    admitted = intime(icustay_id)
    if admitted is None:
        return pd.DataFrame(columns=columns)
    rx = pq.read_table(PARQUET / "PRESCRIPTIONS.parquet",
                       columns=["hadm_id", "startdate", "enddate", "drug", "dose_val_rx",
                                "dose_unit_rx", "route"],
                       filters=[("hadm_id", "==", int(hadm_id))]).to_pandas()
    minutes = lambda c: (pd.to_datetime(rx[c], errors="coerce") - admitted).dt.total_seconds() / 60
    text = lambda c: rx[c].fillna("").astype(str).str.strip().replace({"None": "", "nan": ""})
    return pd.DataFrame({
        "drug": text("drug"),
        "dose": (text("dose_val_rx") + " " + text("dose_unit_rx")).str.strip(),
        "route": text("route"),
        "start_min": minutes("startdate"),
        "end_min": minutes("enddate"),
    }).dropna(subset=["start_min"])


def visible(orders: pd.DataFrame, cutoff: float, is_vehicle=lambda name: False,
            drug_group=lambda name: "Other") -> dict:
    """What the agent could read at ``cutoff``: running orders and every order on record."""
    shown = orders[(orders.start_min >= -LOOKBACK_MIN) & (orders.start_min + DAY_MIN <= cutoff)]
    container = shown.drug.map(is_vehicle).astype(bool)   # empty: still a boolean mask
    vehicles = int(container.sum())
    shown = shown[~container]
    running = shown[shown.end_min.isna() | (shown.end_min >= cutoff)]
    out = {"running": [], "on_record": [], "vehicles": vehicles}
    for _, r in running.drop_duplicates(["drug", "dose", "route", "start_min"]).sort_values(
            "start_min").iterrows():
        out["running"].append({"drug": r.drug, "dose": r.dose, "route": r.route,
                               "group": drug_group(r.drug), "day_from": r.start_min,
                               "day_to": r.start_min + DAY_MIN})
    for drug, block in shown.groupby(shown.drug.str.casefold(), sort=False):
        out["on_record"].append({"drug": block.drug.iloc[0], "group": drug_group(block.drug.iloc[0]),
                                 "routes": sorted({r for r in block.route if isinstance(r, str) and r})[:3],
                                 "orders": int(len(block))})
    out["on_record"].sort(key=lambda o: (o["group"], o["drug"].casefold()))
    return out
