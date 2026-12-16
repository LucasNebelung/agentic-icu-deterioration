"""
Cache bedside-monitor numerics for a subset of MIMIC-III patients.

The MIMIC-III Waveform Database Matched Subset is 2.4 TB and **open access**
(ODbL) - no credentialing, unlike the clinical database.  Nothing about this
port needs the whole thing: a single numerics record is 0.1-3 MB, so the
sensible unit of download is the patient, and this script does exactly that.

    # what exists for this cohort, without downloading any samples
    python tools/fetch_waveforms.py --survey

    # cache the samples for every cohort patient that has a record
    python tools/fetch_waveforms.py --all

    # or a named few
    python tools/fetch_waveforms.py --subject <subject_id> --subject <subject_id>

Records land under ``MIMIC3_WFDB_DIR`` in PhysioNet's own ``pXX/pXXNNNN/``
layout, so a later mirror of the full subset drops in over the top of the cache
without rearranging anything.

Reading the cached samples needs the ``wfdb`` package; surveying does not,
because :func:`mimic_waveforms.parse_header` reads the WFDB header directly.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC))

import pandas as pd  # noqa: E402

import mimic_waveforms as waveforms  # noqa: E402
from mimic_source import MimicSource  # noqa: E402
from paths import MIMIC3_WFDB_DIR  # noqa: E402

pd.set_option("display.width", 200)
pd.set_option("display.max_rows", 300)


def survey(source: MimicSource, subjects: list[int]) -> pd.DataFrame:
    """Header-only lookup: which records exist, how dense, how long, when."""
    stays = source.query(
        "SELECT subject_id, icustay_id, intime, outtime, dbsource, first_careunit FROM cohort"
    )
    rows = []
    for subject_id in subjects:
        records = waveforms.records_for_subject(subject_id)
        if not records:
            continue
        patient_stays = stays[stays["subject_id"] == subject_id]
        for record in records:
            best_overlap, best_stay, offset = 0.0, None, None
            for _, stay in patient_stays.iterrows():
                overlap = record.overlap_hours(stay["intime"], stay["outtime"])
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_stay = stay
                    offset = (
                        record.start - pd.Timestamp(stay["intime"])
                    ).total_seconds() / 60.0
            rows.append(
                {
                    "subject_id": subject_id,
                    "record": record.name,
                    "period_s": round(record.period_seconds, 3),
                    "duration_h": round(record.duration_hours, 1),
                    "n_signals": len(record.signals),
                    "icustay_id": None if best_stay is None else int(best_stay["icustay_id"]),
                    "unit": None if best_stay is None else best_stay["first_careunit"],
                    "overlap_h": round(best_overlap, 1),
                    "start_vs_intime_min": None if offset is None else round(offset, 1),
                    "est_MB": round(
                        record.n_samples * len(record.signals) * 2 / 1_048_576, 2
                    ),
                }
            )
    return pd.DataFrame(rows)


def download(subjects: list[int]) -> None:
    """Fetch every numerics record for these patients into the local cache."""
    total_bytes = 0
    for subject_id in subjects:
        records = waveforms.records_for_subject(subject_id)
        if not records:
            continue
        directory = Path(MIMIC3_WFDB_DIR) / waveforms._record_dir(subject_id)
        for record in records:
            header_path = directory / f"{record.name}.hea"
            header = header_path.read_text(encoding="utf-8", errors="replace")
            data_files = {
                line.split()[0]
                for line in header.splitlines()[1:]
                if line.strip() and not line.startswith("#")
            }
            for data_file in sorted(data_files):
                target = directory / data_file
                if target.exists():
                    print(f"  cached  {subject_id} {data_file} "
                          f"({target.stat().st_size / 1_048_576:.2f} MB)")
                    total_bytes += target.stat().st_size
                    continue
                payload = waveforms._read_or_fetch(subject_id, data_file, timeout=180)
                if payload is None:
                    print(f"  FAILED  {subject_id} {data_file}")
                    continue
                total_bytes += len(payload)
                print(f"  fetched {subject_id} {data_file} "
                      f"({len(payload) / 1_048_576:.2f} MB)")
    print(f"\ncache now holds {total_bytes / 1_048_576:.1f} MB under {MIMIC3_WFDB_DIR}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subject", type=int, action="append", help="Repeatable.")
    parser.add_argument("--all", action="store_true", help="Every patient in the cohort.")
    parser.add_argument("--survey", action="store_true",
                        help="Headers only; report what exists and stop.")
    parser.add_argument("--split", default=None)
    parser.add_argument("--out", type=Path, default=None,
                        help="Write the survey to CSV as well as printing it.")
    args = parser.parse_args()

    source = MimicSource(split=args.split)
    if args.subject:
        subjects = args.subject
    elif args.all or args.survey:
        subjects = source.query(
            "SELECT DISTINCT subject_id FROM cohort ORDER BY 1"
        )["subject_id"].astype(int).tolist()
    else:
        parser.error("give --subject, --all or --survey")

    print(f"looking up {len(subjects)} patients against the matched subset ...")
    frame = survey(source, subjects)
    if frame.empty:
        print("no numerics record exists for any of them")
        return

    print(frame.to_string(index=False))
    n_stays = source.cohort_size()[1]
    covered = frame["icustay_id"].dropna().nunique()
    print(
        f"\n{frame['subject_id'].nunique()} of {len(subjects)} patients have a "
        f"record; {len(frame)} records in total; {covered} of {n_stays} ICU "
        f"stays are covered by one."
    )
    print(f"estimated download for all of them: {frame['est_MB'].sum():.0f} MB")
    near = frame[frame["start_vs_intime_min"].abs() <= 90]
    print(
        f"{len(near)} records start within 90 min of a unit admission - the ones "
        "usable for a forecast made at the door."
    )
    if args.out:
        frame.to_csv(args.out, index=False)
        print(f"survey written to {args.out}")

    if args.survey:
        return
    print("\ndownloading samples ...")
    download(sorted(frame["subject_id"].unique().tolist()))


if __name__ == "__main__":
    main()
