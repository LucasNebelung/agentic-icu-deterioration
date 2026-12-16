"""Temporal leakage of the blinded agent's record, measured on the v6 test windows.

    python tools/leakage_audit.py                  # both parts
    python tools/leakage_audit.py --part served    # only what the tools serve now
    MIRA_AVAILABILITY_QUANTILE=p90 python tools/leakage_audit.py --part served

Two parts. A canary test (inject post-cutoff rows) cannot find this class of leak: the
rows are filtered correctly, on a timestamp that is not the availability time.

``naive`` re-implements in SQL the rule the tools used until 2026-10-14 - every source
filtered on its charttime (LABEVENTS and MICROBIOLOGYEVENTS have no result time,
radiology reports no storetime, PRESCRIPTIONS only a date) - and counts, per source, the
windows that served a row that could not have been known at the window end, by the
MIMIC-IV turnaround. This is the measurement that motivated the fix.

``served`` calls the real fetchers, under the status clock the agent and the console read
behind, for every window, and checks each answer independently against the raw tables:
nothing served before its result time, no order before its day has ended, no running
infusion or line shown with an end, and - the other direction - nothing running at the
edge hidden. Every count there should be 0. See the planning note ``PLAN_AVAILABILITY.md``.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import os

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "agent" / "src"
P = (os.environ.get("MIMIC3_PARQUET_DIR") or os.path.expanduser("~/!Developing_Code/Datasets/mimic-iii_parquet"))
RUNS = ("v6_test_w01", "v6_test_w02", "v6_test_w03")
#: MetaVision lab copy -> the name the agent's Labs give the LABEVENTS result.
MV_LAB_COPIES = {227442: "Potassium (Blood)", 220615: "Creatinine (Blood)", 220645: "Sodium (Blood)",
                 220546: "White Blood Cells (Blood)", 227457: "Platelet Count (Blood)",
                 225624: "Urea Nitrogen (Blood)", 225668: "Lactate (Blood)", 223830: "pH (Blood)"}


def windows() -> pd.DataFrame:
    rows = []
    for w in RUNS:
        for p in json.loads((ROOT / "oracle/runs" / w / "manifest.json").read_text())["patients"]:
            for e in p["window_ends_min"]:
                rows.append(dict(icustay_id=p["icustay_id"], hadm_id=p["hadm_id"],
                                 subject_id=p["subject_id"], end_min=e))
    return pd.DataFrame(rows).drop_duplicates()


def naive(W: pd.DataFrame) -> None:
    """Exposure under the charttime-only rule (the tools before 2026-10-14)."""
    con = duckdb.connect()
    con.execute("SET memory_limit='6GB'")
    con.register("w0", W)
    con.execute(f"""CREATE TABLE w AS SELECT w0.*, i.intime,
        i.intime + to_minutes(w0.end_min::BIGINT) AS cut,
        i.intime - INTERVAL 1440 MINUTE AS lo
        FROM w0 JOIN '{P}/ICUSTAYS.parquet' i USING (icustay_id)""")
    nW = len(W)
    print(f"== naive: charttime-only rule, {nW} windows, {W.icustay_id.nunique()} stays\n")
    pct = lambda n: f"{n} ({100*n/nW:.1f}% of windows)"

    # ---------------------------------------------------------------- notes
    WITHHELD = "('Discharge summary','Social Work','Case Management','Pharmacy')"
    con.execute(f"""CREATE TABLE n AS SELECT w.icustay_id, w.end_min, w.cut, trim(x.category) AS cat,
           x.charttime, x.storetime, x.chartdate,
           date_diff('minute', x.charttime, w.cut) AS age_min
      FROM w JOIN '{P}/NOTEEVENTS.parquet' x ON x.hadm_id = w.hadm_id
     WHERE (x.iserror IS NULL OR x.iserror <> 1) AND trim(x.category) NOT IN {WITHHELD}
       AND ((x.charttime IS NOT NULL AND x.charttime BETWEEN w.lo AND w.cut
             AND (x.storetime IS NULL OR x.storetime <= w.cut))
         OR (x.charttime IS NULL AND x.chartdate + INTERVAL 1439 MINUTE BETWEEN w.lo AND w.cut))""")
    print("NOTES served by the agent rule (rows = note saves x windows)")
    print(con.sql("""SELECT cat, count(*) served,
         count(*) FILTER (WHERE charttime IS NOT NULL AND storetime IS NULL) AS judged_on_charttime_only,
         count(*) FILTER (WHERE charttime IS NULL) AS date_only,
         count(DISTINCT icustay_id::VARCHAR || '-' || end_min::VARCHAR)
            FILTER (WHERE charttime IS NOT NULL AND storetime IS NULL AND age_min < 249) AS win_unstored_lt249
      FROM n GROUP BY cat ORDER BY served DESC""").df().to_string(index=False))
    rad = con.sql("""SELECT count(DISTINCT icustay_id::VARCHAR||'-'||end_min::VARCHAR) FROM n
         WHERE cat='Radiology' AND age_min < 249""").fetchone()[0]
    rad60 = con.sql("""SELECT count(DISTINCT icustay_id::VARCHAR||'-'||end_min::VARCHAR) FROM n
         WHERE cat='Radiology' AND age_min < 60""").fetchone()[0]
    print(f"\nwindows serving a radiology REPORT whose study is < 249 min old (MIMIC-IV median "
          f"report delay): {pct(rad)}; < 60 min old: {pct(rad60)}")
    # storetime-bearing categories: is storetime ever missing (then judged on charttime alone)?
    print(con.sql(f"""SELECT trim(category) cat, count(*) n,
            round(100.0*count(*) FILTER (WHERE storetime IS NULL AND charttime IS NOT NULL)/count(*),2) pct_timed_no_store,
            round(100.0*count(*) FILTER (WHERE charttime IS NULL)/count(*),2) pct_date_only
       FROM '{P}/NOTEEVENTS.parquet' GROUP BY 1 ORDER BY n DESC""").df().to_string(index=False))

    # ---------------------------------------------------------------- labs
    con.execute(f"""CREATE TABLE lab AS SELECT w.icustay_id, w.end_min, d.category,
          date_diff('minute', l.charttime, w.cut) AS age_min, month(l.charttime) AS mon
      FROM w JOIN '{P}/LABEVENTS.parquet' l ON l.hadm_id = w.hadm_id
      JOIN '{P}/D_LABITEMS.parquet' d USING (itemid)
     WHERE l.charttime BETWEEN w.lo AND w.cut""")
    lag = {"Blood Gas": 3, "Hematology": 35, "Chemistry": 66}
    con.register("lagt", pd.DataFrame({"category": list(lag), "lag": list(lag.values())}))
    q = con.sql("""SELECT
       count(DISTINCT icustay_id::VARCHAR||'-'||end_min::VARCHAR) FILTER (WHERE age_min < coalesce(lag, 66)) AS win_early,
       count(*) FILTER (WHERE age_min < coalesce(lag, 66)) AS rows_early,
       count(*) AS rows_served,
       count(DISTINCT icustay_id::VARCHAR||'-'||end_min::VARCHAR) FILTER (WHERE age_min < coalesce(lag,66) + 60 AND mon BETWEEN 5 AND 10) AS win_early_dst
     FROM lab LEFT JOIN lagt USING (category)""").fetchone()
    print(f"\nLABS: {q[2]:,} results served; {q[1]:,} of them drawn less than the analyte class's "
          f"MIMIC-IV median result delay before the edge; windows affected: {pct(q[0])}")
    print(f"  with the summer +60 min LABEVENTS/chart-clock offset added (May-Oct draws): windows {pct(q[3])}")

    # ---------------------------------------------------------------- microbiology
    con.execute(f"""CREATE TABLE mic AS SELECT w.icustay_id, w.end_min, w.cut, m.charttime, m.chartdate,
          m.org_name, m.ab_name, date_diff('minute', coalesce(m.charttime, m.chartdate), w.cut) AS age_min
      FROM w JOIN '{P}/MICROBIOLOGYEVENTS.parquet' m ON m.hadm_id = w.hadm_id
     WHERE coalesce(m.charttime, m.chartdate) BETWEEN w.lo AND w.cut""")
    q = con.sql("""SELECT
       count(DISTINCT icustay_id::VARCHAR||'-'||end_min::VARCHAR) FILTER (WHERE charttime IS NOT NULL AND org_name IS NOT NULL AND age_min < 48*60),
       count(DISTINCT icustay_id::VARCHAR||'-'||end_min::VARCHAR) FILTER (WHERE charttime IS NOT NULL AND ab_name IS NOT NULL AND age_min < 48*60),
       count(DISTINCT icustay_id::VARCHAR||'-'||end_min::VARCHAR) FILTER (WHERE charttime IS NOT NULL AND org_name IS NULL AND age_min < 48*60),
       count(DISTINCT icustay_id::VARCHAR||'-'||end_min::VARCHAR) FILTER (WHERE charttime IS NULL)
     FROM mic""").fetchone()
    print(f"\nMICRO: windows showing an ORGANISM from a specimen < 48 h old: {pct(q[0])}; "
          f"with sensitivities: {pct(q[1])}; a 'no growth' < 48 h old: {pct(q[2])}")
    print(f"  windows where a date-only culture row (no charttime) is in range: {pct(q[3])}")
    dateonly_stays = con.sql(f"""SELECT count(*) FROM (SELECT hadm_id FROM '{P}/MICROBIOLOGYEVENTS.parquet'
       WHERE hadm_id IN (SELECT hadm_id FROM w) GROUP BY 1 HAVING bool_and(charttime IS NULL))""").fetchone()[0]
    print(f"  test admissions whose cultures are ALL date-only (agent then clips on chartdate 00:00): {dateonly_stays}")

    # ---------------------------------------------------------------- prescriptions
    con.execute(f"""CREATE TABLE rx AS SELECT w.icustay_id, w.end_min, w.cut, r.drug, r.drug_type, r.route, r.startdate,
         (r.startdate + INTERVAL 1439 MINUTE) > w.cut AS same_day
      FROM w JOIN '{P}/PRESCRIPTIONS.parquet' r ON r.hadm_id = w.hadm_id
     WHERE r.startdate BETWEEN w.lo AND w.cut""")
    q = con.sql("""SELECT count(*), count(*) FILTER (WHERE same_day),
        count(DISTINCT icustay_id::VARCHAR||'-'||end_min::VARCHAR) FILTER (WHERE same_day) FROM rx""").fetchone()
    print(f"\nPRESCRIPTIONS: {q[0]:,} orders served, {q[1]:,} dated the cut-off's own day "
          f"('prescribed today'); windows with >=1: {pct(q[2])}")
    # Evidence that same-day orders were often written AFTER the edge: the first MetaVision
    # administration of the same drug (name match on the first word) starts after the cut-off.
    con.execute(f"""CREATE TABLE mv AS SELECT i.icustay_id, lower(d.label) AS label, i.starttime
       FROM '{P}/INPUTEVENTS_MV.parquet' i JOIN '{P}/D_ITEMS.parquet' d USING (itemid)
      WHERE i.icustay_id IN (SELECT icustay_id FROM w) AND coalesce(i.cancelreason,0)=0""")
    q = con.sql("""WITH sd AS (SELECT DISTINCT icustay_id, end_min, cut, startdate,
            lower(regexp_extract(drug, '^([A-Za-z]{5,})', 1)) AS stem FROM rx WHERE same_day),
       m AS (SELECT sd.*, (SELECT min(mv.starttime) FROM mv WHERE mv.icustay_id = sd.icustay_id
                 AND mv.starttime >= sd.startdate AND contains(mv.label, sd.stem)) AS first_given
             FROM sd WHERE stem <> '')
       SELECT count(*) FILTER (WHERE first_given IS NOT NULL),
              count(*) FILTER (WHERE first_given > cut AND first_given < startdate + INTERVAL 1 DAY),
              count(DISTINCT icustay_id::VARCHAR||'-'||end_min::VARCHAR) FILTER (WHERE first_given > cut AND first_given < startdate + INTERVAL 1 DAY)
       FROM m""").fetchone()
    print(f"  same-day orders with a matching MV administration: {q[0]}; first given AFTER the edge "
          f"(same day): {q[1]}  -> windows: {pct(q[2])}")

    # ---------------------------------------------------------------- infusions
    con.execute(f"""CREATE TABLE inf AS SELECT w.icustay_id, w.end_min, w.cut, i.starttime, i.endtime, i.storetime
      FROM w JOIN '{P}/INPUTEVENTS_MV.parquet' i USING (icustay_id)
     WHERE i.starttime BETWEEN w.lo AND w.cut AND coalesce(i.amount, 1) > 0""")
    q = con.sql("""SELECT
       count(*) FILTER (WHERE storetime <= cut AND endtime > cut),
       count(DISTINCT icustay_id::VARCHAR||'-'||end_min::VARCHAR) FILTER (WHERE storetime <= cut AND endtime > cut),
       count(*) FILTER (WHERE storetime > cut AND endtime > cut),
       count(*) FILTER (WHERE storetime <= cut)
     FROM inf""").fetchone()
    print(f"\nINFUSIONS (MV): served rows {q[3]:,}; served rows still running past the edge (amount covers "
          f"the future part): {q[0]:,} in {pct(q[1])}; running at the edge but hidden (stored later): {q[2]:,}")
    print(con.sql(f"""SELECT quantile_cont(date_diff('minute', starttime, storetime), [0.1,0.5,0.9]) store_minus_start,
           quantile_cont(date_diff('minute', endtime, storetime), [0.1,0.5,0.9]) store_minus_end
      FROM '{P}/INPUTEVENTS_MV.parquet' WHERE icustay_id IN (SELECT icustay_id FROM w)""").df().to_string(index=False))

    # ---------------------------------------------------------------- refinements
    STOP = "('sodium','potassium','dextrose','insulin','heparin','magnesium','calcium','sterile','water','lactated','famotidine','pantoprazole')"
    print(con.sql(f"""WITH sd AS (SELECT DISTINCT icustay_id, end_min, cut, startdate,
            lower(regexp_extract(drug, '^([A-Za-z]{{5,}})', 1)) AS stem FROM rx WHERE same_day),
       m AS (SELECT sd.*, (SELECT min(mv.starttime) FROM mv WHERE mv.icustay_id = sd.icustay_id
                 AND mv.starttime >= sd.startdate AND contains(mv.label, sd.stem)) AS first_given
             FROM sd WHERE stem <> '' AND stem NOT IN {STOP})
       SELECT count(*) FILTER (WHERE first_given IS NOT NULL) AS matched,
              count(*) FILTER (WHERE first_given > cut + INTERVAL 2 HOUR AND first_given < startdate + INTERVAL 1 DAY) AS given_gt2h_after_edge,
              count(DISTINCT icustay_id::VARCHAR||'-'||end_min::VARCHAR) FILTER (WHERE first_given > cut + INTERVAL 2 HOUR AND first_given < startdate + INTERVAL 1 DAY) AS windows,
              list(DISTINCT stem) FILTER (WHERE first_given > cut + INTERVAL 2 HOUR AND first_given < startdate + INTERVAL 1 DAY)[1:25] AS stems
       FROM m""").df().to_string(index=False))
    q = con.sql("""WITH s AS (SELECT icustay_id, end_min, count(*) n,
            count(*) FILTER (WHERE endtime < cut) ended FROM inf WHERE storetime <= cut GROUP BY 1,2)
       SELECT count(*) FILTER (WHERE ended > 0), count(*) FILTER (WHERE n > 40), median(n), median(ended) FROM s""").fetchone()
    print(f"\nCURRENT THERAPY: windows listing >=1 infusion row that had ENDED before the edge as 'running': "
          f"{pct(q[0])}; windows with > 40 rows (renderer keeps the 40 OLDEST): {pct(q[1])}; median rows {q[2]}, "
          f"median ended {q[3]}")


def served(W: pd.DataFrame) -> None:
    """What the tools serve now, checked against the raw tables, window by window."""
    sys.path.insert(0, str(SRC))
    import mimic_availability as availability
    import mimic_fetch as fetch
    import status_assessment as status
    from mimic_clock import SINGLE_ENTRY_MINUTES, tasked_clock
    from mimic_source import MimicSource

    print(f"\n== served: {len(W)} windows, {W.icustay_id.nunique()} stays, "
          f"{availability.describe()}\n")
    source = MimicSource()
    fails: dict[str, set] = {}
    counts: dict[str, int] = {}

    def flag(check: str, key, n: int = 1) -> None:
        fails.setdefault(check, set())
        counts[check] = counts.get(check, 0)
        if n:
            fails[check].add(key)
            counts[check] += n

    def running_spans(frame, cut, d_items):
        """Labels of MetaVision spans running at the edge, from the raw rows."""
        if frame is None or frame.empty:
            return set()
        f = frame
        if "statusdescription" in f.columns:
            f = f[f["statusdescription"].astype(str).str.strip() != "Rewritten"]
        if "cancelreason" in f.columns:
            f = f[pd.to_numeric(f["cancelreason"], errors="coerce").fillna(0) == 0]
        start = (pd.to_datetime(f["starttime"]) - intime).dt.total_seconds() / 60
        end = (pd.to_datetime(f["endtime"]) - intime).dt.total_seconds() / 60
        # no floor on the start since 2026-12-07: the tools read the whole admission (was 24 h, then 48 h)
        live = f[(start <= cut) & (end > cut) & (end - start > SINGLE_ENTRY_MINUTES)]
        if "amount" in live.columns:
            amount = pd.to_numeric(live["amount"], errors="coerce")
            live = live[amount.isna() | (amount > 0)]
        labels = live.merge(d_items[["itemid", "label"]], on="itemid", how="left")["label"]
        return {str(x).strip() for x in labels.dropna()}

    t0 = time.time()
    for n_stay, (stay_id, block) in enumerate(W.groupby("icustay_id"), 1):
        stay = source.load_stay(int(stay_id))
        intime = pd.Timestamp(stay.intime)
        d_items = stay.dictionaries.get("d_items", pd.DataFrame())
        # MetaVision's copies of ten common labs, keyed by the LABEVENTS name the agent shows
        chart = stay.chart if stay.chart is not None else pd.DataFrame(columns=["itemid"])
        mv_copies = {}
        for mv_item, name in MV_LAB_COPIES.items():
            rows = chart[chart["itemid"].astype("Int64") == mv_item]
            if len(rows):
                minutes = (pd.to_datetime(rows["charttime"]) - intime).dt.total_seconds() / 60
                stored = (pd.to_datetime(rows["storetime"]) - intime).dt.total_seconds() / 60
                mv_copies[name] = np.column_stack([minutes, pd.to_numeric(rows["valuenum"], errors="coerce"),
                                                   np.maximum(stored, minutes)])
        # the raw rows behind an earlier admission's discharge summary: its note and both admissions (2026-12-07)
        raw_notes = source.con.execute(
            """SELECT n.row_id, n.subject_id, n.hadm_id, trim(n.category) AS category, n.chartdate,
                      a.dischtime AS its_discharge, c.admittime AS this_admission
               FROM v_note n JOIN v_admission a ON a.hadm_id = n.hadm_id JOIN v_admission c ON c.hadm_id = ?
               WHERE n.subject_id = ? AND trim(n.category) = 'Discharge summary'""",
            [int(stay.hadm_id), int(stay.subject_id)]).df().set_index("row_id")
        for cut in sorted(block["end_min"].astype(int)):
            key = (int(stay_id), cut)
            clock = tasked_clock(int(stay_id), stay.intime, cut, mode=status.STATUS_MODE,
                                 grace=status.STATUS_GRACE)
            try:
                labs = fetch.fetch_labs(stay, clock)
                urine = fetch.fetch_urine_chemistry(stay, clock)
                micro = fetch.fetch_microbiology_all(stay, clock)
                imaging = fetch.fetch_imaging(stay, clock, None)
                notes = fetch.fetch_free_text(stay, clock, None, None)
                therapy = fetch.fetch_current_therapy(stay, clock)
                procedures = fetch.fetch_procedures_performed(stay, clock)
                support = fetch.fetch_respiratory_support(stay, clock)
                fetch.fetch_ventilator_table(stay, clock)            # RespiratorySupport's table (since 2026-12-03)
                fetch.fetch_respiratory_entries(stay, clock)         # its other entries (since 2026-12-06)
                fetch.fetch_fluid_balance(stay, clock)
                background = fetch.fetch_background(stay, clock)
                fetch.fetch_vital_sign_results(stay, clock)
                fetch.fetch_nursing_assessment(stay, clock)
                fetch.fetch_chart_overview(stay, clock)
            except Exception as exc:  # noqa: BLE001 - counted, not raised
                flag("tool raised", key)
                print("  raised", key, repr(exc)[:200])
                continue
            audit = clock.audit()
            flag("boundary violation (offset past the edge)", key, len(audit["violations"]))
            flag("late entry (storetime past the edge)", key, len(audit["late_entry_accesses"]))

            # labs: a result with a MetaVision copy not before the copy reached the chart
            # (checked against the raw rows); every other one not before its turnaround
            early = before_chart = 0
            for panel in (labs, urine):
                for a in panel["analytes"]:
                    name = f"{a['analyte']} ({a['fluid']})"
                    delay = availability.lab_delay_by_name(name)
                    copies = mv_copies.get(name)
                    for r in [a["latest"], *a["history"]]:
                        same = None
                        if copies is not None and r.get("value") is not None:
                            same = copies[np.isclose(copies[:, 1], r["value"])
                                          & (np.abs(copies[:, 0] - r["offset"]) < 1)]
                        if same is not None and len(same):
                            before_chart += same[:, 2].min() > cut + 1e-9
                        elif r.get("basis") != "result time":
                            early += cut - r["offset"] < delay - 1e-9
            flag("lab result before its turnaround", key, early)
            flag("lab result before its copy reached the ICU chart", key, before_chart)

            # lab clock: a served draw time agrees with MetaVision's copy of the same value,
            # not an hour off it (LABEVENTS runs 60 min early for most of the year)
            off = 0
            for panel in (labs, urine):
                for a in panel["analytes"]:
                    copies = mv_copies.get(f"{a['analyte']} ({a['fluid']})")
                    if copies is None:
                        continue
                    for r in [a["latest"], *a["history"]]:
                        if r.get("value") is None:
                            continue
                        same = copies[np.isclose(copies[:, 1], r["value"]) &
                                      (np.abs(copies[:, 0] - r["offset"]) <= 90)]
                        if len(same):
                            nearest = same[np.argmin(np.abs(same[:, 0] - r["offset"])), 0]
                            off += abs(abs(nearest - r["offset"]) - 60) < 1
            flag("lab draw time an hour off the MetaVision copy", key, off)

            # cultures: no stage before its time, no organism or sensitivity before its stage
            bad = 0
            for sp in micro["specimens"]:
                age, delays, stage = cut - sp["taken_offset"], availability.micro_delays(sp["site"]), sp["stage"]
                need = {"no_growth": delays["negative_final"]}.get(stage, delays.get(stage, 0))
                bad += age < need - 1e-9
                bad += bool(sp["organisms"]) and stage not in ("organism", "sensitivities")
                bad += any(o["sensitivities"] for o in sp["organisms"]) and stage != "sensitivities"
            flag("culture result before its stage", key, bad)

            # radiology: no report before its turnaround
            flag("radiology report before its turnaround", key, sum(
                cut - r["offset"] < availability.radiology_delay(r["offset"]) - 1e-9
                for r in imaging["reports"] if str(r.get("category")).strip() == "Radiology"))

            # orders: none whose dated day has not ended
            orders = therapy["medications"] + background["history"]["medications"]
            flag("order before its day ended", key, sum(m["offset"] > cut for m in orders))

            # discharge summaries: only an earlier admission's, written before this admission began, that admission
            # discharged before the ICU admission (since 2026-12-07 the agent reads up to two)
            unsafe = 0
            for n in notes.get("notes", []):
                if n.get("category") != "Discharge summary":
                    continue
                row_id = int(str(n.get("source", ":-1")).split(":")[1])
                raw = raw_notes.loc[row_id] if row_id in raw_notes.index else None
                unsafe += (raw is None or not n.get("prior_admission") or int(raw["hadm_id"]) == int(stay.hadm_id)
                           or pd.Timestamp(raw["chartdate"]).normalize()
                           >= pd.Timestamp(raw["this_admission"]).normalize()
                           or pd.Timestamp(raw["its_discharge"]) >= intime)
            flag("discharge summary not safely of an earlier admission", key, unsafe)

            # spans: what runs at the edge is shown as running, nothing else is
            truth = running_spans(getattr(stay, "input_mv", None), cut, d_items)
            shown = {i["drug"] for i in therapy["infusions"] if i["running"]}
            flag("infusion shown running that had stopped", key, len(shown - truth))
            flag("infusion running at the edge not shown", key, len(truth - shown))
            flag("running infusion shown with end or total", key, sum(
                bool(i["ended"] or i["amount"]) for i in therapy["infusions"] if i["running"]))
            truth = running_spans(getattr(stay, "procedure_mv", None), cut, d_items)
            shown = {str(p["procedure"]).strip() for p in procedures if p["in_place"]}
            flag("line/procedure shown in place that had ended", key, len(shown - truth))
            flag("line/procedure in place at the edge not shown", key, len(truth - shown))
            ventilated = any("ventilation" in x.lower() and "non" not in x.lower() for x in truth)
            flag("invasive ventilation at the edge, status says otherwise", key,
                 int(ventilated and support.get("status") != "invasive ventilation"))
            # and the other way round (2026-12-07: any ventilator value ever charted used to say 'intubated')
            flag("status says invasive ventilation, none at the edge", key,
                 int(not ventilated and support.get("status") == "invasive ventilation"))
        if n_stay % 10 == 0:
            print(f"  {n_stay} stays, {time.time() - t0:.0f} s", flush=True)

    n = len(W)
    print(f"\n{'check':58s} {'windows':>8s} {'rows':>7s}")
    for check in fails:
        print(f"{check:58s} {len(fails[check]):5d} ({100 * len(fails[check]) / n:4.1f}%) {counts[check]:7d}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--part", choices=("naive", "served", "both"), default="both")
    args = parser.parse_args()
    W = windows()
    if args.part in ("naive", "both"):
        naive(W)
    if args.part in ("served", "both"):
        served(W)


if __name__ == "__main__":
    main()
