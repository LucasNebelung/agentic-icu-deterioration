"""Table 2 of the thesis (sample characteristics), with how sick the patients are at the sampled windows.

    python results/cohort_severity.py            # computes, prints the aggregates, writes the table

Review notes of 2026-11-30 on Table 3 of the draft asked for the criteria as proxies of how sick each sample is, compared
across the samples, and for a more compact table.
So the table gives, for each of the four samples (LightGBM training, LightGBM test, agent validation, agent test), its
patients and, at the end of every sampled window, two proxies of severity: invasive ventilation running and a
vasopressor running. The NEWS2 at t was a third proxy until the review note of 2026-12-02 dropped it from
table and text. Nothing here reads an Oracle label.

Definitions (all from what was visible at the window end t, by the thesis's availability rules):
- invasive ventilation: a PROCEDUREEVENTS_MV span of item 225792 with start <= t < end (a span is visible from start);
- vasopressor: an INPUTEVENTS_MV row of norepinephrine, epinephrine, dopamine, phenylephrine or vasopressin
  (agent/src/mimic_items.py, inotropes excluded) with start <= t < end and a rate > 0, not 'Rewritten'.
Aggregates only; the window-level frame is not written to disk.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import duckdb
import pandas as pd
import os

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "oracle" / "runs"
P = (os.environ.get("MIMIC3_PARQUET_DIR") or os.path.expanduser("~/!Developing_Code/Datasets/mimic-iii_parquet"))
OUT_JSON = REPO / "results" / "output" / "cohort_severity.json"
#: The thesis table this script writes (LaTeX sources not in this repository): set THESIS_TABLE_SAMPLE to its path.
TABLE = Path(os.environ["THESIS_TABLE_SAMPLE"]) if os.environ.get("THESIS_TABLE_SAMPLE") else None
H = pd.Timedelta(hours=1)
VASO = (221906, 221289, 221662, 221749, 222315)    # norepinephrine, epinephrine, dopamine, phenylephrine, vasopressin


def sample_windows() -> pd.DataFrame:
    """The labelled windows of the four samples (Figure 4, bottom row)."""
    rows = []
    def add(run, role, keep=lambda alias: True):
        for p in json.loads((RUNS / run / "manifest.json").read_text())["patients"]:
            if keep(p["alias"]):
                for e in p["window_ends_min"]:
                    rows.append(dict(role=role, alias=p["alias"], icustay_id=int(p["icustay_id"]), end_min=int(e)))
    num = lambda a: int(a.split("_")[0][1:])
    # the official_v2 sets (2026-12-09): training and validation hold the same patients and windows as v1; the agent
    # test grew from 100 to 299 patients on 2026-12-08 (the first 100 unchanged), 897 windows
    add("official_v2_train", "LightGBM training")
    add("official_v2_val", "LightGBM test", lambda a: 101 <= num(a) <= 200)
    add("official_v2_val", "Agent validation", lambda a: num(a) <= 20)
    add("official_v2_test_agent", "Agent test")
    return pd.DataFrame(rows)


def severity(W: pd.DataFrame) -> pd.DataFrame:
    con = duckdb.connect()
    con.execute("SET memory_limit='6GB'"); con.execute("PRAGMA threads=4")
    st = W[["icustay_id"]].drop_duplicates()
    con.register("st0", st)
    stays = con.sql(f"SELECT i.icustay_id, i.intime FROM '{P}/ICUSTAYS.parquet' i JOIN st0 USING (icustay_id)").df()
    W = W.merge(stays, on="icustay_id", validate="many_to_one")
    W["T"] = W.intime + pd.to_timedelta(W.end_min, unit="min")
    con.register("st", stays)
    vent = con.sql(f"""SELECT p.icustay_id, p.starttime, p.endtime FROM '{P}/PROCEDUREEVENTS_MV.parquet' p
        JOIN st USING (icustay_id) WHERE p.itemid = 225792""").df()
    vaso = con.sql(f"""SELECT i.icustay_id, i.starttime, i.endtime FROM '{P}/INPUTEVENTS_MV.parquet' i JOIN st USING (icustay_id)
        WHERE i.itemid IN ({','.join(map(str, VASO))}) AND i.statusdescription <> 'Rewritten' AND i.rate > 0""").df()
    running = lambda spans, stay, T: bool(((spans.icustay_id == stay) & (spans.starttime <= T) & (spans.endtime > T)).any())
    W["vent"] = [running(vent, s, T) for s, T in zip(W.icustay_id, W["T"])]
    W["vaso"] = [running(vaso, s, T) for s, T in zip(W.icustay_id, W["T"])]
    W["hours"] = W.end_min / 60
    return W


def demographics(ids) -> dict:
    con = duckdb.connect()
    con.register("ids", pd.DataFrame({"icustay_id": list(ids)}))
    d = con.execute(f"""SELECT i.icustay_id, i.first_careunit, i.intime, i.outtime, p.gender, p.dob, a.deathtime,
               a.hospital_expire_flag
        FROM ids JOIN '{P}/ICUSTAYS.parquet' i USING (icustay_id)
        JOIN '{P}/PATIENTS.parquet' p ON p.subject_id = i.subject_id
        JOIN '{P}/ADMISSIONS.parquet' a ON a.hadm_id = i.hadm_id""").df()
    age = (d.intime - d.dob).dt.days / 365.25
    los = (d.outtime - d.intime).dt.total_seconds() / 3600
    icu_death = d.deathtime.notna() & (d.deathtime <= d.outtime) & (d.deathtime >= d.intime - pd.Timedelta(hours=1))
    n = len(d)
    out = {"n": n, "age": [age.median(), age.quantile(.25), age.quantile(.75)], "female": int((d.gender == "F").sum()),
           "los": [los.median(), los.quantile(.25), los.quantile(.75)], "icu_death": int(icu_death.sum()),
           "hosp_death": int(d.hospital_expire_flag.sum())}
    for u in ("MICU", "SICU", "CSRU", "CCU", "TSICU"):
        out[u] = int((d.first_careunit == u).sum())
    return out


def compute() -> dict:
    """Review note of 02.12. on Table 2: panel A by split struck, its patient rows moved under the four samples
    of panel B. So every column is one sample (LightGBM training, LightGBM test, agent validation, agent test), with
    its patients first and its sampled windows below."""
    pool = pd.read_parquet(RUNS / "pool_eligible_v7.parquet")
    pool = pool[pool.eligible]
    cand = dict(zip(pool.icustay_id.astype(int), pool.monitored_candidates))
    W = severity(sample_windows())
    S = {}
    for role, d in W.groupby("role", sort=False):
        ids = sorted(d.icustay_id.unique())
        q = lambda s: [float(s.median()), float(s.quantile(.25)), float(s.quantile(.75))]
        c = [cand.get(int(i)) for i in ids]
        S[role] = demographics(ids) | {
            "candidates": None if any(x is None for x in c) else int(sum(c)),
            "windows": len(d), "patients": int(d.alias.nunique()), "hours": q(d.hours),
            "vent": int(d.vent.sum()), "vaso": int(d.vaso.sum())}
    res = {"samples": S}
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(res, indent=1, default=float))
    return res


def table(res: dict) -> str:
    S = res["samples"]
    fmt_q = lambda v: f"{v[0]:.0f} [{v[1]:.0f}, {v[2]:.0f}]"
    pct = lambda k, n: f"{k:,} ({100 * k / n:.0f} \\%)"
    cols = list(S)
    mc = lambda s: "\\makecell[br]{" + "\\\\".join(f"\\textbf{{{w}}}" for w in s.split(" ", 1)) + "}"
    head = " & ".join([""] + [mc(c) for c in cols]) + r" \\"
    row = lambda label, f: label + " & " + " & ".join(f(S[c]) for c in cols) + r" \\"
    lines_p = [row("Patients", lambda a: f"{a['n']:,}"),
               row("Candidate windows (2-h grid)", lambda a: "--" if a["candidates"] is None else f"{a['candidates']:,}"),
               row("Age, years, median [IQR]", lambda a: fmt_q(a["age"])),
               row("Female", lambda a: pct(a["female"], a["n"])),
               row("First care unit, \\%\\textsuperscript{a}",
                   lambda a: "/".join(f"{100 * a[u] / a['n']:.0f}" for u in ("MICU", "SICU", "CSRU", "CCU", "TSICU"))),
               row("ICU stay, hours, median [IQR]", lambda a: fmt_q(a["los"])),
               row("Died in the ICU", lambda a: pct(a["icu_death"], a["n"])),
               row("Died in hospital", lambda a: pct(a["hosp_death"], a["n"]))]
    lines_w = [row("Sampled windows", lambda b: f"{b['windows']:,}"),
               row("Hours since ICU admission, median [IQR]", lambda b: "{:.1f} [{:.1f}, {:.1f}]".format(*b["hours"])),
               row("Invasive ventilation running at $t$", lambda b: pct(b["vent"], b["windows"])),
               row("Vasopressor running at $t$", lambda b: pct(b["vaso"], b["windows"]))]
    col = "@{}>{\\raggedright\\arraybackslash}X*{4}{>{\\raggedleft\\arraybackslash}p{2.6cm}}@{}"
    return ("% GENERATED by results/cohort_severity.py (code repo); review notes of 30.11. (proxies of how sick the\n"
            "% samples are, compact) and 02.12. (no split panel; NEWS2 dropped). Do not edit by hand.\n"
            f"\\begin{{tabularx}}{{\\linewidth}}{{{col}}}\n\\toprule\n" + head + "\n\\midrule\n"
            + "\n".join(lines_p) + "\n\\addlinespace[3pt]\n"
            "\\multicolumn{5}{@{}l}{\\textit{At the end $t$ of the sampled windows}} \\\\\n"
            + "\n".join(lines_w) + "\n\\bottomrule\n\\end{tabularx}\n")


if __name__ == "__main__":
    res = compute()
    print(json.dumps(res, indent=1, default=float))
    if "--no-table" not in sys.argv and TABLE is not None:
        TABLE.write_text(table(res))
        print("table:", TABLE)
