"""
Build the multimodal MIMIC-III cohort: FIDDLE labels x notes x waveforms.

    python tools/build_multimodal_cohort.py --out src/raw/cohort

Run by ``fetch_mimic_bundle.sh`` after the downloads, or on its own once the
four inputs are in place.

---------------------------------------------------------------------------
The four inputs
---------------------------------------------------------------------------
``MIMIC3_DIR``       MIMIC-III v1.4. ICUSTAYS/ADMISSIONS/PATIENTS for the
                     skeleton, NOTEEVENTS for note presence.
``FIDDLE_DIR``       FIDDLE_mimic3/population/{ARF,Shock}_{4,12}h.csv and
                     mortality_48h.csv - cohort membership, onset hour, label.
``MIMIC3_WFDB_DIR``  RECORDS-numerics from the waveform matched subset.
``BENCH_DIR``        testset.csv from mimic3-benchmarks: the published
                     subject-level split, 5,070 of 33,798 subjects held out.

---------------------------------------------------------------------------
The tiers, and why there are three rather than one
---------------------------------------------------------------------------
``tier_A``  FIDDLE cohort AND >=1 admissible note AND a waveform numerics
            record overlapping the stay.
            The showcase set: every modality present, so an agent run on it can
            actually use all three. Expect this to be small - see the warning
            about eras below.

``tier_B``  FIDDLE cohort AND >=1 note.
            The training set. Thousands of stays, enough for LightGBM on
            structured features and for note-conditioned finetuning. Waveforms
            absent, which for a tabular baseline costs nothing.

``tier_C``  the FIDDLE cohort as published.
            The reference set, for reproducing FIDDLE's own numbers and for
            checking that A and B are not weird subsets of it.

Every tier carries ``is_test`` from the published split, so a number computed
on any of them is comparable with the benchmark literature.

---------------------------------------------------------------------------
Eras, and a prediction that was wrong
---------------------------------------------------------------------------
**FIDDLE's MIMIC-III cohort is MetaVision-only.** ``generate_labels.py`` reads
``icustays_MV.csv`` (N = 23,620) and defines ARF from itemids 225792/225794/
220339 and shock from 221906/221289/221662/222315/221749 - every one of them
>= 220000, so CareVue stays cannot carry a label at all.

An earlier version of this file predicted that tier A would therefore be small,
on the reasoning that the waveform matched subset leans CareVue. Measured over
all 61,532 MIMIC-III ICU stays, that is backwards:

    era          stays    with a numerics record    coverage
    carevue     37,776                     6,331       16.8%
    metavision  23,620                    10,955       46.4%

The waveform subset leans **MetaVision**, which is FIDDLE's era, so all five
tasks come out at 45-47% waveform coverage rather than the ~20% a
database-wide rate would suggest:

    task            N        with waveform     positives   prevalence
    Shock_4h       19,342     9,017 (46.6%)      1,423       14.9 -> 15.8%
    Shock_12h      17,588     8,155 (46.4%)        659        7.8 ->  8.1%
    ARF_4h         15,873     7,462 (47.0%)      1,447       18.3 -> 19.4%
    ARF_12h        14,174     6,620 (46.7%)        672        9.7 -> 10.2%
    mortality_48h   8,577     3,825 (44.6%)        389       12.0 -> 10.2%

Prevalence barely moves under the restriction, and for mortality the coverage
is flat across FIDDLE's own partitions (44.6 / 44.3 / 44.9), so restricting to
monitored patients neither skews the labels nor corrupts the split.

The estimate is kept here because the script still measures rather than assumes
- an extract with a different era mix would give different numbers, and the
warning that fires when tier A is too small to model is still worth having.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

pd.set_option("display.width", 200)
pd.set_option("display.max_rows", 200)

FIDDLE_TASKS = ["ARF_4h", "ARF_12h", "Shock_4h", "Shock_12h", "mortality_48h"]

#: Note categories written after the admission ends. Never counted as evidence
#: that a stay "has notes" for a prediction task - the whole point of the
#: boundary is that these are unavailable at prediction time.
RETROSPECTIVE_CATEGORIES = ("Discharge summary",)


def _p(name: str, default: str) -> Path:
    return Path(os.getenv(name, default)).expanduser()


def _first_with_csvs(candidates: list[Path]) -> Path:
    """First candidate that actually contains CSVs.

    Existence is not enough. ``fetch_mimic_bundle.sh --dry-run`` creates the
    destination directories before deciding not to download into them, so an
    empty ``mimic-eicu-fiddle-feature-1.0.0/FIDDLE_mimic3/population/`` shadowed
    the real files sitting in the repo and the build died reporting the wrong
    path as missing.
    """
    for path in candidates:
        if path.exists() and any(path.rglob("*.csv")):
            return path
    return candidates[0]


def _find(directory: Path, stem: str) -> Path | None:
    for suffix in (".csv", ".csv.gz"):
        for cased in (stem, stem.lower()):
            candidate = directory / f"{cased}{suffix}"
            if candidate.exists():
                return candidate
    return None


def _scan(con: duckdb.DuckDBPyConnection, path: Path) -> str:
    """Relation expression with lower-cased columns.

    The full release ships upper-case headers and the demo ships lower-case;
    everything downstream assumes lower-case. DuckDB's ``normalize_names`` is
    not used because it renames ``label`` to ``_label``.
    """
    # Column *names* do not depend on inferred types, so the probe uses default
    # sampling and returns instantly. The read itself samples a bounded million
    # rows on anything large: sample_size=-1 scans the whole file, which costs
    # 9.5 s on the 103 MB PRESCRIPTIONS and minutes on the 4.3 GB CHARTEVENTS.
    probe = f"read_csv_auto('{path}', header=true)"
    columns = con.sql(f"SELECT * FROM {probe} LIMIT 0").columns
    projection = ", ".join(f'"{c}" AS "{c.lower()}"' for c in columns)
    sample = -1 if path.stat().st_size <= 32 * 1024 * 1024 else 1_048_576
    reader = f"read_csv_auto('{path}', header=true, sample_size={sample})"
    return f"SELECT {projection} FROM {reader}"


# --------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------


def load_fiddle(fiddle_dir: Path) -> pd.DataFrame:
    """One row per ICU stay per task: membership, onset hour, label, partition.

    The published schema is not what the FIDDLE repo writes, and assuming the
    repo's names silently produced zero parsed tasks:

        ARF_*.csv / Shock_*.csv   ID, {task}_ONSET_HOUR, {task}_LABEL
        mortality_48h.csv         ID, stay, partition, mortality_LABEL, y_true

    ``ID`` is the ``icustay_id`` - the repo's ``ICUSTAY_ID`` was renamed on
    release. Two extra columns come free with the mortality file and are worth
    taking rather than reconstructing:

    ``partition``  FIDDLE's own train/val/test assignment. Authoritative for
                   that task, and better than re-deriving it from
                   mimic3-benchmarks' testset.csv.
    ``stay``       the benchmark's filename, ``<subject_id>_episodeN_*.csv``,
                   which carries the subject id. ARF and Shock have neither, so
                   they need ICUSTAYS for the subject join and testset.csv for
                   the split.
    """
    frames = []
    searched = list(fiddle_dir.rglob("*.csv"))
    if not searched:
        raise SystemExit(
            f"no FIDDLE population CSVs under {fiddle_dir}.\n"
            "Run: ./tools/fetch_mimic_bundle.sh --stage fiddle"
        )

    for task in FIDDLE_TASKS:
        matches = [p for p in searched if p.stem.lower() == task.lower()]
        if not matches:
            print(f"  ! no population file found for task {task}")
            continue
        path = matches[0]
        frame = pd.read_csv(path)
        frame.columns = [c.strip().lower() for c in frame.columns]

        # "id" exactly, or anything containing "icustay", so both the released
        # schema and the repo's own output parse.
        stay_col = (
            "id" if "id" in frame.columns
            else next((c for c in frame.columns if "icustay" in c), None)
        )
        label_col = next((c for c in frame.columns if c.endswith("label")), None)
        onset_col = next((c for c in frame.columns if "onset" in c), None)
        if stay_col is None or label_col is None:
            print(f"  ! {path.name}: no id/label column in {list(frame.columns)}")
            continue

        out = pd.DataFrame({
            "icustay_id": pd.to_numeric(frame[stay_col], errors="coerce").astype("Int64"),
            "task": task,
            "label": pd.to_numeric(frame[label_col], errors="coerce").astype("Int64"),
            "onset_hour": (pd.to_numeric(frame[onset_col], errors="coerce")
                           if onset_col else pd.NA),
            "fiddle_partition": (frame["partition"] if "partition" in frame.columns
                                 else pd.NA),
        })
        # The benchmark filename is the only place ARF/Shock-style files do not
        # have, and mortality does: <subject_id>_episodeN_timeseries.csv
        if "stay" in frame.columns:
            out["subject_id_from_stay"] = (
                frame["stay"].astype(str).str.extract(r"^(\d+)_")[0]
                .pipe(pd.to_numeric, errors="coerce").astype("Int64")
            )
        else:
            out["subject_id_from_stay"] = pd.NA

        out = out.dropna(subset=["icustay_id"])
        frames.append(out)

        split_note = ""
        if out["fiddle_partition"].notna().any():
            counts = out["fiddle_partition"].value_counts().to_dict()
            split_note = f"  partition={counts}"
        print(f"  {task:14s} n={len(out):>7,}  positives={int(out['label'].sum()):>6,}"
              f"  ({out['label'].mean():.1%}){split_note}")

    if not frames:
        raise SystemExit("no FIDDLE task could be parsed")
    return pd.concat(frames, ignore_index=True)


def load_waveform_index(wfdb_dir: Path) -> pd.DataFrame:
    """subject_id -> numerics records, from the open-access RECORDS-numerics."""
    path = wfdb_dir / "RECORDS-numerics"
    if not path.exists():
        raise SystemExit(
            f"{path} not found.\n"
            "Run: ./tools/fetch_mimic_bundle.sh --stage wfdb-index"
        )
    rows = []
    for line in path.read_text().splitlines():
        line = line.strip()
        match = re.match(r"p\d\d/p(\d{6})/(\S+)", line)
        if match:
            rows.append({"subject_id": int(match.group(1)),
                         "record": match.group(2),
                         "path": line})
    frame = pd.DataFrame(rows)
    print(f"  {len(frame):,} numerics records for {frame.subject_id.nunique():,} patients")
    return frame


def load_test_split(bench_dir: Path) -> pd.DataFrame:
    path = bench_dir / "testset.csv"
    if not path.exists():
        raise SystemExit(
            f"{path} not found.\n"
            "Run: ./tools/fetch_mimic_bundle.sh --stage benchmark"
        )
    frame = pd.read_csv(path, header=None, names=["subject_id", "is_test"])
    print(f"  {len(frame):,} subjects, {int(frame.is_test.sum()):,} held out for test")
    return frame


# --------------------------------------------------------------------------
# Build
# --------------------------------------------------------------------------


def build(mimic_dir: Path, fiddle_dir: Path, wfdb_dir: Path, bench_dir: Path,
          out_dir: Path, min_notes: int = 1, skip_notes: bool = False,
          waveform_limit: int = 300) -> None:
    con = duckdb.connect()
    con.execute("PRAGMA threads=4")

    print("\n--- MIMIC-III skeleton ---")
    # Only ICUSTAYS is required. ADMISSIONS and PATIENTS are joined when
    # present and filled with NA when not, because MIMIC-III downloads
    # alphabetically and PATIENTS arrives after NOTEEVENTS - so a cohort built
    # mid-download would otherwise fail on a table it barely uses. What is
    # missing is named rather than silently absent.
    missing: list[str] = []
    for view, stem, required in (("icustay", "ICUSTAYS", True),
                                 ("admission", "ADMISSIONS", False),
                                 ("patient", "PATIENTS", False)):
        path = _find(mimic_dir, stem)
        if path is None:
            if required:
                raise SystemExit(
                    f"{stem} not found under {mimic_dir}.\n"
                    "Run: ./tools/fetch_mimic_bundle.sh --stage mimic3"
                )
            missing.append(stem)
            continue
        con.execute(f"CREATE OR REPLACE VIEW v_{view} AS {_scan(con, path)}")

    select = ["i.icustay_id", "i.subject_id", "i.hadm_id", "i.dbsource",
              "i.first_careunit", "i.intime", "i.outtime", "i.los"]
    joins = ""
    if "ADMISSIONS" not in missing:
        select += ["a.admission_location", "a.admittime", "a.edregtime",
                   "a.hospital_expire_flag", "a.deathtime"]
        joins += " JOIN v_admission a USING(hadm_id)"
    if "PATIENTS" not in missing:
        select += ["p.gender"]
        joins += " JOIN v_patient p ON p.subject_id = i.subject_id"

    stays = con.sql(f"SELECT {', '.join(select)} FROM v_icustay i{joins}").df()
    for column in ("admission_location", "admittime", "edregtime",
                   "hospital_expire_flag", "deathtime", "gender"):
        if column not in stays.columns:
            stays[column] = pd.NA

    if missing:
        print(f"  ! not downloaded yet, joined as NA: {', '.join(missing)}")
    print(f"  {len(stays):,} ICU stays, {stays.subject_id.nunique():,} patients")
    print("  by source system:")
    for era, n in stays.dbsource.value_counts().items():
        print(f"    {era:12s} {n:>7,}")

    print("\n--- FIDDLE populations ---")
    fiddle = load_fiddle(fiddle_dir)
    fiddle_stays = set(fiddle.icustay_id.dropna().astype(int))
    print(f"  {len(fiddle_stays):,} distinct ICU stays across all tasks")

    in_fiddle = stays[stays.icustay_id.isin(fiddle_stays)]
    print(f"  matched to ICUSTAYS: {len(in_fiddle):,}")
    era_counts = in_fiddle.dbsource.value_counts().to_dict()
    print(f"  era of the FIDDLE cohort: {era_counts}")
    if era_counts.get("carevue", 0) == 0:
        print("  (as expected: FIDDLE defines ARF and shock from MetaVision-only "
              "itemids, so CareVue stays cannot carry a label)")

    print("\n--- notes ---")
    note_counts = pd.DataFrame(
        columns=["icustay_id", "notes_in_stay", "notes_before_icu", "notes_admission"]
    )
    notes_path = None if skip_notes else _find(mimic_dir, "NOTEEVENTS")

    if skip_notes:
        # MIMIC-III downloads alphabetically, so NOTEEVENTS lands hours after
        # ICUSTAYS. The FIDDLE x waveform intersection does not depend on it and
        # is worth having early; every stay comes out has_notes=False and tier B
        # collapses onto tier C until the real file arrives.
        print("  SKIPPED (--skip-notes). tier_B is not meaningful in this run.")
    elif notes_path is None:
        raise SystemExit(
            f"NOTEEVENTS not found under {mimic_dir}.\n"
            "This is the whole point of the full release - re-run stage mimic3,\n"
            "or pass --skip-notes to build the FIDDLE x waveform cohort now."
        )
    else:
        con.execute(f"CREATE OR REPLACE VIEW v_note AS {_scan(con, notes_path)}")
        total_notes = con.sql("SELECT count(*) FROM v_note").fetchone()[0]
        if total_notes == 0:
            raise SystemExit(
                "NOTEEVENTS has 0 rows. MIMIC3_DIR is pointing at the demo, "
                "which ships a header-only NOTEEVENTS. Point it at the full "
                "release."
            )
        print(f"  {total_notes:,} notes in this extract")
        print(con.sql("""
            SELECT category, count(*) AS notes, count(DISTINCT hadm_id) AS admissions
            FROM v_note GROUP BY 1 ORDER BY notes DESC LIMIT 12
        """).df().to_string(index=False))

        # Notes counted per *stay*, and only those a prediction at the cutoff
        # could have seen: charted before ICU discharge and not a discharge
        # summary. Counting per admission would credit a stay with a note
        # written during a different stay of the same admission.
        excluded = ", ".join(f"'{c}'" for c in RETROSPECTIVE_CATEGORIES)
        con.register("stays_df", stays)
        note_counts = con.sql(f"""
            SELECT s.icustay_id,
                   count(*) FILTER (WHERE n.charttime IS NOT NULL
                                      AND n.charttime <= s.outtime) AS notes_in_stay,
                   count(*) FILTER (WHERE n.charttime IS NOT NULL
                                      AND n.charttime <= s.intime) AS notes_before_icu,
                   count(*) AS notes_admission
            FROM stays_df s
            JOIN v_note n ON n.hadm_id = s.hadm_id
            WHERE n.category NOT IN ({excluded})
              AND (n.iserror IS NULL OR CAST(n.iserror AS VARCHAR) NOT IN ('1','1.0'))
            GROUP BY 1
        """).df()
        print(f"  {len(note_counts):,} stays have >=1 non-discharge note in the admission")

    print("\n--- waveforms ---")
    waveforms = load_waveform_index(wfdb_dir)

    print("\n--- published test split ---")
    split = load_test_split(bench_dir)

    # ---------------------------------------------------------------- assemble
    cohort = (
        stays.merge(note_counts, on="icustay_id", how="left")
             .merge(split, on="subject_id", how="left")
    )
    for col in ("notes_in_stay", "notes_before_icu", "notes_admission"):
        cohort[col] = cohort[col].fillna(0).astype(int)
    cohort["in_split"] = cohort.is_test.notna()
    cohort["is_test"] = cohort.is_test.fillna(0).astype(int)

    # FIDDLE ships its own partition for the mortality task, and it is the one
    # its published numbers were computed on. Where present it wins; ARF and
    # Shock have none, so those fall back to the subject-level benchmark split
    # - which does not cover them completely, hence the warning below.
    fiddle_part = (
        fiddle.dropna(subset=["fiddle_partition"])
              .drop_duplicates("icustay_id")
              .set_index("icustay_id")["fiddle_partition"]
    )
    cohort["fiddle_partition"] = cohort.icustay_id.map(fiddle_part)
    cohort["split_source"] = np.where(
        cohort.fiddle_partition.notna(), "fiddle",
        np.where(cohort.in_split, "mimic3-benchmarks", "none"),
    )
    cohort["is_test"] = np.where(
        cohort.fiddle_partition.notna(),
        (cohort.fiddle_partition == "test").astype(int),
        cohort.is_test,
    )
    # Under --skip-notes the note count is unknown, not zero. Treating it as
    # zero empties tiers A and B and makes the mode useless for the thing it
    # exists to answer, so the filter is held open and every tier is relabelled
    # "notes unverified" in the output instead.
    cohort["has_notes"] = (
        pd.Series(True, index=cohort.index) if skip_notes
        else cohort.notes_in_stay >= min_notes
    )
    cohort["notes_verified"] = not skip_notes
    cohort["in_fiddle"] = cohort.icustay_id.isin(fiddle_stays)

    wave_by_subject = waveforms.groupby("subject_id")["record"].count()
    cohort["n_waveform_records_patient"] = (
        cohort.subject_id.map(wave_by_subject).fillna(0).astype(int)
    )
    cohort["has_waveform_patient"] = cohort.n_waveform_records_patient > 0

    # Patient-level waveform presence is not stay-level: a record may sit in a
    # different admission entirely. Narrowing to records that overlap the stay
    # needs the record headers, which stage `waveforms` fetches - so this is
    # deliberately a candidate flag, refined below for tier A only.
    tier_a_candidates = cohort[
        cohort.in_fiddle & cohort.has_notes & cohort.has_waveform_patient
    ].copy()

    print("\n" + "=" * 74)
    print("COHORT")
    print("=" * 74)

    def _line(name: str, frame: pd.DataFrame) -> None:
        eras = frame.dbsource.value_counts().to_dict()
        test = int(frame.is_test.sum())
        print(f"  {name:38s} {len(frame):>7,} stays  "
              f"{frame.subject_id.nunique():>6,} patients  "
              f"test={test:>5,}  {eras}")

    unverified = " [notes UNVERIFIED]" if skip_notes else ""
    _line("all ICU stays", cohort)
    _line("in FIDDLE (tier C)", cohort[cohort.in_fiddle])
    _line(f"  + has notes (tier B){unverified}", cohort[cohort.in_fiddle & cohort.has_notes])
    _line(f"  + waveform record (tier A cand.){unverified}", tier_a_candidates)
    if not skip_notes:
        _line("has notes, any cohort", cohort[cohort.has_notes])
    _line("waveform record, any cohort", cohort[cohort.has_waveform_patient])

    # Per-task, because the tiers are a union across five cohorts and the task
    # that matters is the one being modelled.
    print("\nPer task: FIDDLE cohort x waveform" +
          (" (notes not yet checked)" if skip_notes else " x notes"))
    per_task = []
    for task in FIDDLE_TASKS:
        ids = set(fiddle[fiddle.task == task].icustay_id.dropna().astype(int))
        frame = cohort[cohort.icustay_id.isin(ids)]
        labels = frame.icustay_id.map(
            fiddle[fiddle.task == task].set_index("icustay_id")["label"])
        wf = frame[frame.has_waveform_patient]
        wf_labels = wf.icustay_id.map(
            fiddle[fiddle.task == task].set_index("icustay_id")["label"])
        per_task.append({
            "task": task,
            "N": len(frame),
            "prev": round(float(labels.mean()), 3) if len(labels) else None,
            "with_waveform": len(wf),
            "wf_%": round(len(wf) / len(frame) * 100, 1) if len(frame) else None,
            "wf_pos": int(wf_labels.sum()) if len(wf_labels) else 0,
            "wf_prev": round(float(wf_labels.mean()), 3) if len(wf_labels) else None,
            "wf_test": int(wf.is_test.sum()),
            "wf_no_split": int((wf.split_source == "none").sum()),
        })
    print(pd.DataFrame(per_task).to_string(index=False))

    tier_c = cohort[cohort.in_fiddle].copy()
    tier_b = cohort[cohort.in_fiddle & cohort.has_notes].copy()
    tier_a = tier_a_candidates

    # ---------------------------------------------------------------- labels
    print("\nLabel prevalence by tier (from FIDDLE, not re-derived):")
    label_rows = []
    for task in FIDDLE_TASKS:
        task_frame = fiddle[fiddle.task == task].set_index("icustay_id")["label"]
        row = {"task": task}
        for name, frame in (("tier_C", tier_c), ("tier_B", tier_b), ("tier_A", tier_a)):
            labels = frame.icustay_id.map(task_frame).dropna()
            row[f"{name}_n"] = len(labels)
            row[f"{name}_pos"] = int(labels.sum())
            row[f"{name}_prev"] = round(labels.mean(), 3) if len(labels) else None
        label_rows.append(row)
    labels_table = pd.DataFrame(label_rows)
    print(labels_table.to_string(index=False))

    # ---------------------------------------------------------------- warnings
    print("\nRead before using any of this:")
    warnings: list[str] = []
    if len(tier_a) < 200:
        warnings.append(
            f"tier A is {len(tier_a)} stays. That is a case series, not a "
            "training set - use it for qualitative agent runs and report it as "
            "such. Train on tier B."
        )
    if tier_c.dbsource.nunique() == 1:
        warnings.append(
            f"the FIDDLE cohort is entirely {tier_c.dbsource.iloc[0]}. Any "
            "result on it is a result about that era's charting, and the "
            "CareVue half of MIMIC-III is out of scope by construction."
        )
    unsplit = int((~tier_b.in_split).sum())
    if unsplit:
        warnings.append(
            f"{unsplit} tier-B stays have no entry in the published split "
            "(their subject is outside mimic3-benchmarks' 33,798). They are "
            "marked is_test=0 but in_split=False - drop them before reporting "
            "against the benchmark."
        )
    if skip_notes:
        warnings.append(
            "--skip-notes was used: has_notes is UNVERIFIED, not true. Tier B "
            "is therefore identical to tier C and tier A is really "
            "FIDDLE x waveform. Re-run without the flag once NOTEEVENTS has "
            "downloaded."
        )
    no_split = int((tier_a.split_source == "none").sum())
    if no_split:
        warnings.append(
            f"{no_split} tier-A stays have no split assignment at all. FIDDLE "
            "publishes a partition only for mortality_48h; ARF and Shock fall "
            "back to mimic3-benchmarks' subject-level testset.csv, which does "
            "not cover their whole cohort. Either drop these or make a seeded "
            "subject-level split for those two tasks - and reserve the "
            "benchmark split for the mortality comparison, where it is exact."
        )
    warnings.append(
        "waveform presence here is per *patient*, from RECORDS-numerics. "
        "Whether a record actually overlaps the ICU stay needs its header; "
        "stage `waveforms` fetches those, after which "
        "mimic_waveforms.records_for_stay() gives the stay-level answer. "
        "Expect tier A to shrink."
    )
    for i, text in enumerate(warnings, 1):
        print(f"  {i}. {text}")

    # ---------------------------------------------------------------- write
    out_dir.mkdir(parents=True, exist_ok=True)
    wide = fiddle.pivot_table(index="icustay_id", columns="task",
                              values=["label", "onset_hour"], aggfunc="first")
    wide.columns = [f"{task}_{kind}" for kind, task in wide.columns]
    wide = wide.reset_index()

    for name, frame in (("tier_A", tier_a), ("tier_B", tier_b), ("tier_C", tier_c)):
        merged = frame.merge(wide, on="icustay_id", how="left")
        path = out_dir / f"cohort_{name}.csv"
        merged.to_csv(path, index=False)
        print(f"\nwrote {path}  ({len(merged):,} rows, {len(merged.columns)} columns)")

    cohort.merge(wide, on="icustay_id", how="left").to_csv(
        out_dir / "cohort_all_stays.csv", index=False)

    # Waveform manifest.
    #
    # Capped by default, and the cap is the point. Tier A is ~6,700 patients /
    # ~15,600 numerics records; at the 3.7 MB mean measured over the demo's 37
    # records that is **~56 GB and ~47 hours** on a 350 KB/s link. The whole
    # reason for fetching per patient rather than mirroring the 2.4 TB subset
    # was to avoid exactly that, so the default takes a sample and the full
    # list is written beside it for anyone who really wants it.
    #
    # The sample is seeded and stratified on the split, so the subset that gets
    # monitor data is not accidentally all training stays.
    all_subjects = sorted(tier_a.subject_id.unique())
    if waveform_limit and len(all_subjects) > waveform_limit:
        rng = np.random.default_rng(42)
        by_split = tier_a.drop_duplicates("subject_id")[["subject_id", "is_test"]]
        chosen: list[int] = []
        for _, group in by_split.groupby("is_test"):
            take = max(1, round(waveform_limit * len(group) / len(by_split)))
            ids = group.subject_id.to_numpy()
            chosen += list(rng.choice(ids, size=min(take, len(ids)), replace=False))
        wanted = set(int(s) for s in chosen[:waveform_limit])
    else:
        wanted = set(all_subjects)

    manifest = out_dir / "waveform_download_manifest.txt"
    lines = [f"{row.path}.hea" for row in
             waveforms[waveforms.subject_id.isin(wanted)].itertuples()]
    manifest.write_text("\n".join(lines) + ("\n" if lines else ""))

    full = out_dir / "waveform_all_tier_A.txt"
    all_lines = [f"{row.path}.hea" for row in
                 waveforms[waveforms.subject_id.isin(set(all_subjects))].itertuples()]
    full.write_text("\n".join(all_lines) + ("\n" if all_lines else ""))

    mean_mb = 3.68  # measured over the 37 demo numerics records
    print(f"\nwrote {manifest}")
    print(f"  {len(lines):,} records for {len(wanted):,} patients"
          f"  (~{len(lines) * mean_mb / 1024:.1f} GB)")
    if len(wanted) < len(all_subjects):
        print(f"  capped from {len(all_subjects):,} tier-A patients / "
              f"{len(all_lines):,} records (~{len(all_lines) * mean_mb / 1024:.0f} GB)"
              f" - raise with --waveform-limit, or 0 for all")
        print(f"  full list written to {full}")

    summary = {
        "generated": pd.Timestamp.now().isoformat(),
        "mimic3_dir": str(mimic_dir),
        "n_stays_total": int(len(cohort)),
        "tiers": {
            name: {
                "stays": int(len(frame)),
                "patients": int(frame.subject_id.nunique()),
                "test_stays": int(frame.is_test.sum()),
                "eras": frame.dbsource.value_counts().to_dict(),
            }
            for name, frame in (("tier_A", tier_a), ("tier_B", tier_b), ("tier_C", tier_c))
        },
        "labels": labels_table.to_dict("records"),
        "warnings": warnings,
    }
    (out_dir / "cohort_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(f"wrote {out_dir / 'cohort_summary.json'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path,
                        default=Path(__file__).resolve().parent.parent / "src/raw/cohort")
    parser.add_argument("--min-notes", type=int, default=1,
                        help="Minimum notes charted within the ICU stay to count as 'has notes'.")
    parser.add_argument("--waveform-limit", type=int, default=300,
                        help="Patients to put in the waveform manifest "
                             "(seeded, stratified on the split). 0 = all, "
                             "which for tier A is ~56 GB. Default 300 ~ 2.5 GB.")
    parser.add_argument("--skip-notes", action="store_true",
                        help="Build without NOTEEVENTS (it downloads last). "
                             "Gives the FIDDLE x waveform intersection now; "
                             "tier_B is not meaningful until you re-run without it.")
    args = parser.parse_args()

    datasets = _p("DATASETS_ROOT", str(Path.home() / "!Developing_Code" / "Datasets"))
    build(
        mimic_dir=_p("MIMIC3_DIR", str(datasets / "mimic-iii-clinical-database-1.4")),
        fiddle_dir=_p("FIDDLE_DIR", str(_first_with_csvs([
            datasets / "mimic-eicu-fiddle-feature-1.0.0",
            datasets / "fiddle-mimic3-population",          # was agent/FIDDLE until 2026-12-03
        ]))),
        wfdb_dir=_p("MIMIC3_WFDB_DIR", str(datasets / "mimic3wdb-matched")),
        bench_dir=_p("BENCH_DIR", str(datasets / "mimic3-benchmarks-split")),
        out_dir=args.out,
        min_notes=args.min_notes,
        skip_notes=args.skip_notes,
        waveform_limit=args.waveform_limit,
    )


if __name__ == "__main__":
    main()
