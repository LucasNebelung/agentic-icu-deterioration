"""When a result reached the record, estimated from MIMIC-IV.

    python tools/build_availability_delays.py

MIMIC-III stores no result time for three sources the agent reads: ``LABEVENTS``
(``charttime`` is the draw), ``MICROBIOLOGYEVENTS`` (the specimen) and radiology
reports (the study; ``storetime`` is null in all 522,279 rows). MIMIC-IV - same
hospital, same laboratory - does, so the delay from draw/specimen/study to result is
measured there and applied to MIMIC-III as a rule: a value becomes visible at
``charttime + delay``. Median for the main analysis, p90 for the sensitivity analysis
(``MIRA_AVAILABILITY_QUANTILE``). See the planning note ``PLAN_AVAILABILITY.md``.

Population: hospital admissions with an ICU stay, anchor_year_group 2008-2010 or
2011-2013 (the MetaVision years of MIMIC-III). Writes aggregates only - no row of
patient data - to ``src/availability_delays.json``.

Microbiology is staged, because a culture is not one result. Per specimen and per
specimen class: the first result of a positive specimen (for blood cultures the
positive bottle's Gram stain, the only interim step MIMIC-IV times), the organism, the
sensitivities, and for a negative specimen the final "no growth". MIMIC-IV stores a
blood culture's organism and sensitivities at the final report, days after the ward
was called - so that stage is later than the bedside knew it, and stated as such.
"""

from __future__ import annotations

import json
import os
from datetime import date
from pathlib import Path

import duckdb

PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT / "src" / "availability_delays.json"
DATASETS = Path(os.environ.get("MIMIC_DATASETS", Path.home() / "!Developing_Code/Datasets"))
IV = DATASETS / "mimiciv_parquet"
III = DATASETS / "mimic-iii_parquet"
MIN_N = 100

#: Specimen classes, as SQL predicates on ``spec_type_desc`` (both releases name them alike).
#: ``main`` restricts MIMIC-IV to the tests that make up the culture itself, so an antigen,
#: AFB or fungal culture on the same specimen does not stand in for its result.
MICRO_CLASSES = {
    "blood_culture": {
        "spec": "spec_type_desc LIKE 'BLOOD CULTURE%'",
        "main": "test_name IN ('Blood Culture, Routine', 'Aerobic Bottle Gram Stain', "
                "'Anaerobic Bottle Gram Stain')"},
    "urine": {
        "spec": "spec_type_desc LIKE 'URINE%'",
        "main": "test_name IN ('URINE CULTURE', 'REFLEX URINE CULTURE')"},
    "respiratory": {
        "spec": "spec_type_desc IN ('SPUTUM', 'BRONCHOALVEOLAR LAVAGE', 'BRONCHIAL WASHINGS', "
                "'Mini-BAL', 'TRACHEAL ASPIRATE', 'BRONCHIAL BRUSH')",
        "main": "test_name IN ('RESPIRATORY CULTURE', 'GRAM STAIN')"},
    "mrsa_screen": {
        "spec": "spec_type_desc IN ('MRSA SCREEN', 'Staph aureus Screen')",
        "main": "TRUE"},
    "stool": {"spec": "spec_type_desc = 'STOOL'", "main": "TRUE"},
}
#: Everything else; its predicate is "none of the above".
OTHER = "other"


def quantiles(con, sql: str) -> dict:
    n, p50, p90 = con.execute(f"""SELECT count(*), quantile_cont(m, 0.5), quantile_cont(m, 0.9)
                                  FROM ({sql}) WHERE m IS NOT NULL AND m >= 0""").fetchone()
    return {"n": int(n), "p50": round(float(p50), 1), "p90": round(float(p90), 1)} if n else {"n": 0}


def main() -> None:
    con = duckdb.connect()
    con.execute("SET memory_limit='8GB'")
    con.execute(f"""CREATE TABLE stays AS SELECT i.hadm_id, i.intime, i.outtime
        FROM '{IV}/icu/icustays.parquet' i JOIN '{IV}/hosp/patients.parquet' p USING (subject_id)
        WHERE p.anchor_year_group IN ('2008 - 2010', '2011 - 2013')""")
    con.execute("CREATE TABLE hadm AS SELECT DISTINCT hadm_id FROM stays")
    out: dict = {
        "built": str(date.today()),
        "source": "MIMIC-IV 3.1, storetime - charttime; hospital admissions with an ICU stay, "
                  "anchor_year_group 2008-2010 / 2011-2013",
        "unit": "minutes",
        "quantiles": ["p50", "p90"],
    }

    # ---- labs: per itemid, then per category, then overall ------------------------
    con.execute(f"""CREATE TABLE lab AS SELECT l.itemid, lower(d.category) AS category,
            date_diff('second', l.charttime, l.storetime) / 60.0 AS m
        FROM '{IV}/hosp/labevents.parquet' l JOIN '{IV}/hosp/d_labitems.parquet' d USING (itemid)
        WHERE l.charttime IS NOT NULL AND l.storetime IS NOT NULL
          -- drawn in the span the agent reads: the day before the unit and the stay itself
          AND EXISTS (SELECT 1 FROM stays s WHERE s.hadm_id = l.hadm_id
                      AND l.charttime BETWEEN s.intime - INTERVAL 24 HOUR AND s.outtime)""")
    by_item = con.execute("""SELECT itemid, count(*) n, quantile_cont(m, 0.5) p50,
            quantile_cont(m, 0.9) p90 FROM lab WHERE m >= 0 GROUP BY 1""").fetchall()
    out["lab_itemid"] = {str(i): {"n": n, "p50": round(a, 1), "p90": round(b, 1)}
                         for i, n, a, b in by_item if n >= MIN_N}
    out["lab_category"] = {c: quantiles(con, f"SELECT m FROM lab WHERE category = '{c}'")
                           for c in ("blood gas", "chemistry", "hematology")}
    out["lab_default"] = quantiles(con, "SELECT m FROM lab")
    # The physician console names a lab "label (fluid)" and carries no itemid. Several
    # MIMIC-III itemids can share a name; the slower one is taken.
    d3 = con.execute(f"""SELECT itemid, trim(label), trim(fluid), lower(category)
                         FROM '{III}/D_LABITEMS.parquet'""").fetchall()
    by_name: dict = {}
    for itemid, label, fluid, category in d3:
        delay = (out["lab_itemid"].get(str(itemid)) or out["lab_category"].get(category)
                 or out["lab_default"])
        key = f"{label} ({fluid})"
        old = by_name.get(key)
        if old is None or delay["p50"] > old["p50"]:
            by_name[key] = {"p50": delay["p50"], "p90": max(delay["p90"], old["p90"] if old else 0)}
    out["lab_name"] = dict(sorted(by_name.items()))

    # ---- radiology reports: before the ICU and during it ---------------------------
    con.execute(f"""CREATE TABLE rad AS SELECT DISTINCT r.note_id,
            date_diff('second', r.charttime, r.storetime) / 60.0 AS m,
            CASE WHEN r.charttime BETWEEN s.intime AND s.outtime THEN 'icu'
                 WHEN r.charttime BETWEEN s.intime - INTERVAL 24 HOUR AND s.intime THEN 'pre_icu'
            END AS phase
        FROM '{IV}/note/radiology.parquet' r JOIN stays s USING (hadm_id)
        WHERE r.note_type = 'RR' AND r.charttime IS NOT NULL AND r.storetime IS NOT NULL""")
    out["radiology"] = {p: quantiles(con, f"SELECT m FROM rad WHERE phase = '{p}'")
                        for p in ("pre_icu", "icu")}

    # ---- microbiology: per specimen class and stage --------------------------------
    con.execute(f"""CREATE TABLE mic AS SELECT * FROM '{IV}/hosp/microbiologyevents.parquet'
        WHERE hadm_id IN (SELECT hadm_id FROM hadm)
          AND charttime IS NOT NULL AND storetime IS NOT NULL""")
    named = " OR ".join(f"({c['spec']})" for c in MICRO_CLASSES.values())
    classes = {**MICRO_CLASSES, OTHER: {"spec": f"NOT ({named})", "main": "TRUE"}}
    out["micro"] = {}
    for name, c in classes.items():
        con.execute(f"""CREATE OR REPLACE TABLE spec AS SELECT micro_specimen_id,
                min(charttime) AS taken, bool_or(org_name IS NOT NULL) AS positive,
                min(storetime) AS first_result,
                min(storetime) FILTER (WHERE org_name IS NOT NULL) AS organism,
                min(storetime) FILTER (WHERE ab_name IS NOT NULL) AS sensitivities,
                max(storetime) AS final
            FROM mic WHERE ({c['spec']}) AND ({c['main']}) GROUP BY 1""")
        stage = lambda col, where: quantiles(
            con, f"SELECT date_diff('second', taken, {col}) / 60.0 AS m FROM spec WHERE {where}")
        out["micro"][name] = {
            # Only a blood culture has a positive flag of its own: the bottle signals and the
            # ward is called with the Gram stain. Elsewhere the first result is a Gram stain
            # done on every specimen, which says nothing yet about what will grow.
            **({"positive_flag": stage("first_result", "positive")}
               if name == "blood_culture" else {}),
            "organism": stage("organism", "positive"),
            "sensitivities": stage("sensitivities", "positive AND sensitivities IS NOT NULL"),
            "negative_final": stage("final", "NOT positive"),
        }
    out["micro_classes"] = {k: v["spec"] for k, v in MICRO_CLASSES.items()}

    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {OUT.relative_to(PROJECT)}: {len(out['lab_itemid'])} lab itemids, "
          f"{len(out['lab_name'])} lab names")
    print("radiology", out["radiology"])
    for name, stages in out["micro"].items():
        print(f"  {name:13s}", {s: (v.get('p50'), v.get('p90'), v['n']) for s, v in stages.items()})
    print("lab categories", out["lab_category"], "default", out["lab_default"])


if __name__ == "__main__":
    main()
