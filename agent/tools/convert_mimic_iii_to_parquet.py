"""
One-off CSV -> zstd parquet mirror of a MIMIC-III extract.

Not needed for the demo: at 95 MB, ``MimicSource`` reads it into memory once
and a per-stay query is instantaneous.  It *is* needed for the credentialed
full release, where ``CHARTEVENTS`` is ~330 million rows and ~33 GB
uncompressed - too large to materialise and painfully slow as a CSV view,
because DuckDB re-parses the whole file on every query.

Parquet fixes both: column pruning means a query for six itemids reads six
columns, and the row-group statistics let DuckDB skip everything that cannot
contain the stay being loaded.  A per-stay lookup against full ``CHARTEVENTS``
drops from minutes to well under a second.

    MIMIC3_DIR=/path/to/mimic-iii-clinical-database-1.4 \
    MIMIC3_PARQUET_DIR=/path/to/mimic-iii_parquet \
    python tools/convert_mimic_iii_to_parquet.py

Written beside the raw data under the credentialed-data root, never inside this
repository.  Column names are lower-cased on the way through, which is the only
schema difference between the full release and the demo.

``--sort-by`` matters more than it looks.  Writing ``CHARTEVENTS`` ordered by
``icustay_id`` clusters each stay into a handful of row groups, so the skipping
above actually skips; without it the rows for one stay are spread across the
whole file and every query touches everything.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import duckdb

SRC = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC))

from paths import MIMIC3_DIR, MIMIC3_PARQUET_DIR  # noqa: E402

#: Every MIMIC-III v1.4 table, with the column each is worth clustering on.
TABLES: dict[str, str | None] = {
    "ADMISSIONS": "hadm_id",
    "CALLOUT": "hadm_id",
    "CAREGIVERS": None,
    "CHARTEVENTS": "icustay_id",
    "CPTEVENTS": "hadm_id",
    "DATETIMEEVENTS": "icustay_id",
    "DIAGNOSES_ICD": "hadm_id",
    "DRGCODES": "hadm_id",
    "D_CPT": None,
    "D_ICD_DIAGNOSES": None,
    "D_ICD_PROCEDURES": None,
    "D_ITEMS": None,
    "D_LABITEMS": None,
    "ICUSTAYS": "icustay_id",
    "INPUTEVENTS_CV": "icustay_id",
    "INPUTEVENTS_MV": "icustay_id",
    "LABEVENTS": "hadm_id",
    "MICROBIOLOGYEVENTS": "hadm_id",
    "NOTEEVENTS": "hadm_id",
    "OUTPUTEVENTS": "icustay_id",
    "PATIENTS": "subject_id",
    "PRESCRIPTIONS": "hadm_id",
    "PROCEDUREEVENTS_MV": "icustay_id",
    "PROCEDURES_ICD": "hadm_id",
    "SERVICES": "hadm_id",
    "TRANSFERS": "hadm_id",
}


def _find(source: Path, stem: str) -> Path | None:
    for name in (stem, stem.lower()):
        for suffix in (".csv", ".csv.gz"):
            candidate = source / f"{name}{suffix}"
            if candidate.exists():
                return candidate
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(MIMIC3_DIR))
    parser.add_argument("--out", type=Path, default=Path(MIMIC3_PARQUET_DIR))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--memory-limit", default="6GB",
                        help="DuckDB spills to disk above this; keep it below free RAM.")
    parser.add_argument("--table", action="append", help="Convert only these. Repeatable.")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    source, out = args.source, args.out
    if not source.exists():
        sys.exit(f"source not found: {source}")
    out.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect()
    con.execute(f"PRAGMA threads={args.threads}")
    con.execute(f"PRAGMA memory_limit='{args.memory_limit}'")
    con.execute(f"PRAGMA temp_directory='{out / '.duckdb_tmp'}'")

    wanted = args.table or list(TABLES)
    for stem in wanted:
        sort_by = TABLES.get(stem)
        target = out / f"{stem}.parquet"
        if target.exists() and not args.overwrite:
            print(f"  skip     {stem} (exists)")
            continue
        path = _find(source, stem)
        if path is None:
            print(f"  MISSING  {stem}")
            continue

        started = time.time()
        reader = f"read_csv_auto('{path}', header=true, sample_size=-1)"
        columns = con.sql(f"SELECT * FROM {reader} LIMIT 0").columns
        projection = ", ".join(f'"{c}" AS "{c.lower()}"' for c in columns)
        order = ""
        if sort_by and sort_by in {c.lower() for c in columns}:
            order = f" ORDER BY {sort_by}"
        con.execute(
            f"""COPY (SELECT {projection} FROM {reader}{order})
                TO '{target}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 200000)"""
        )
        n_rows = con.sql(f"SELECT count(*) FROM read_parquet('{target}')").fetchone()[0]
        size_mb = target.stat().st_size / 1_048_576
        print(
            f"  wrote    {stem:22s} {n_rows:>12,} rows  {size_mb:>8.1f} MB"
            f"  {time.time() - started:>6.1f}s"
            + (f"  clustered on {sort_by}" if order else "")
        )

    print(f"\nparquet mirror at {out}")
    print("Point MIMIC3_PARQUET_DIR at it; MimicSource prefers parquet over CSV.")


if __name__ == "__main__":
    main()
