"""
One subject-level train/validate/test partition, shared by every task.

    python tools/build_splits.py --audit

Why one split and not three
---------------------------
Three expert models - ARF, shock, mortality - trained on three separately drawn
splits would each be internally clean and jointly useless.  A patient could be
in ARF-train and in shock-test, so the moment the three are compared on the same
patients, or an agent is allowed to consult more than one of them about the same
stay, the held-out set is no longer held out.  A single partition over
``subject_id`` removes the possibility rather than managing it: a patient is on
the same side of the line for every task, every horizon and every model.

Where the assignments come from
-------------------------------
1. **FIDDLE's published partition**, where it exists.  It covers the
   ``mortality_48h`` cohort - 8,577 stays, 7,520 patients - and is the partition
   the only reproducible published number on these tasks was computed against.
2. **mimic3-benchmarks' subject-level ``testset.csv``** for everyone else it
   covers.  Measured on this cohort, the two agree on **100%** of the 8,577
   stays they both cover, so this is not a second split being reconciled with
   the first - it is the same split, seen through a second file.
3. **A seeded MD5 of the subject id**, at the benchmark's own test rate
   (5,070 / 33,798 = 15.0%), for the patients neither file covers.  Reproducible
   from the seed alone.

Validation is carved out of train the same way, at FIDDLE's own rate (1,278 of
7,313 non-test stays = 17.5%), and is a function of ``subject_id`` only - not of
the model seed - so the three experts see the same fold.

The audit is not decoration
---------------------------
``--audit`` re-derives, from the written file, that no ``subject_id`` and no
``hadm_id`` appears on two sides, for every task and every pair of tasks.  It
prints the numbers rather than asserting them, because "we split by patient" is
a claim about code that is easy to make and easy to get wrong.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
from pathlib import Path

import pandas as pd

SRC = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC))

from paths import RAW_DIR  # noqa: E402

TASKS = ["ARF_4h", "ARF_12h", "Shock_4h", "Shock_12h", "mortality_48h"]

#: mimic3-benchmarks holds out 5,070 of 33,798 subjects; FIDDLE takes 1,278 of
#: its 7,313 non-test stays for validation.  Both rates are inherited rather
#: than chosen, so the parts we generate look like the parts we were given.
TEST_RATE = 5070 / 33798
VAL_RATE_OF_TRAIN = 1278 / 7313


def _bucket(subject_id: int, salt: str, seed: int) -> float:
    digest = hashlib.md5(f"{salt}:{seed}:{int(subject_id)}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def build(cohort: pd.DataFrame, seed: int) -> pd.DataFrame:
    """subject_id -> split, with the source of each decision recorded."""
    subjects = (cohort.groupby("subject_id")
                .agg(fiddle=("fiddle_partition", lambda s: s.dropna().unique()[0]
                             if s.notna().any() else None),
                     benchmark_covered=("in_split", "max"),
                     benchmark_test=("is_test", "max"))
                .reset_index())

    # A subject FIDDLE placed on two sides would make the whole scheme
    # unsound, so it is checked rather than assumed.
    multi = (cohort[cohort.fiddle_partition.notna()]
             .groupby("subject_id").fiddle_partition.nunique())
    if (multi > 1).any():
        raise SystemExit(f"{(multi > 1).sum()} subjects straddle FIDDLE partitions")

    split = pd.Series(pd.NA, index=subjects.index, dtype=object)
    source = pd.Series(pd.NA, index=subjects.index, dtype=object)

    has_fiddle = subjects.fiddle.notna()
    split[has_fiddle] = subjects.loc[has_fiddle, "fiddle"]
    source[has_fiddle] = "fiddle"

    covered = subjects.benchmark_covered.fillna(False).astype(bool) & ~has_fiddle
    split[covered & subjects.benchmark_test.eq(1)] = "test"
    split[covered & subjects.benchmark_test.ne(1)] = "train"
    source[covered] = "mimic3-benchmarks"

    rest = split.isna()
    draw = subjects.loc[rest, "subject_id"].map(lambda s: _bucket(s, "test", seed))
    split[rest] = ["test" if d < TEST_RATE else "train" for d in draw]
    source[rest] = "seeded"

    subjects["split"] = split
    subjects["split_source"] = source

    # Validation, carved from train only, decided per subject and independent of
    # any model seed so the three experts share the fold.
    #
    # FIDDLE's own subjects are skipped: FIDDLE already carved a validation fold
    # out of them, and carving a second one moved 1,046 mortality stays out of
    # train and silently replaced the published partition this file exists to
    # preserve. Only the subjects we assigned ourselves need a fold of ours.
    needs_val = subjects.split.eq("train") & subjects.split_source.ne("fiddle")
    val_draw = subjects.loc[needs_val, "subject_id"].map(lambda s: _bucket(s, "val", seed))
    subjects.loc[needs_val & (val_draw < VAL_RATE_OF_TRAIN).reindex(
        subjects.index, fill_value=False), "split"] = "val"

    return subjects[["subject_id", "split", "split_source"]]


def audit(cohort: pd.DataFrame, splits: pd.DataFrame) -> dict:
    """Re-derive the disjointness claims from the written file."""
    frame = cohort.merge(splits, on="subject_id", how="left", suffixes=("", "_new"))
    report: dict = {"unassigned_stays": int(frame.split.isna().sum())}

    # A patient, and an admission, must never appear on two sides.
    for key in ("subject_id", "hadm_id"):
        straddling = frame.groupby(key).split.nunique()
        report[f"{key}_on_multiple_sides"] = int((straddling > 1).sum())

    per_task = {}
    for task in TASKS:
        column = f"{task}_label"
        if column not in frame.columns:
            continue
        task_frame = frame[frame[column].notna()]
        counts = task_frame.groupby("split").agg(
            stays=("icustay_id", "size"), patients=("subject_id", "nunique"),
            prevalence=(column, "mean"))
        per_task[task] = {
            str(k): {"stays": int(v.stays), "patients": int(v.patients),
                     "prevalence": round(float(v.prevalence), 4)}
            for k, v in counts.iterrows()}
    report["per_task"] = per_task

    # The reason the shared split exists: no patient held out for one task may
    # be a training patient for another.
    cross = {}
    for left, right in itertools.combinations(
            [t for t in TASKS if f"{t}_label" in frame.columns], 2):
        left_test = set(frame.loc[frame[f"{left}_label"].notna()
                                  & frame.split.eq("test"), "subject_id"])
        right_train = set(frame.loc[frame[f"{right}_label"].notna()
                                    & frame.split.isin(["train", "val"]), "subject_id"])
        cross[f"{left}.test n {right}.train"] = len(left_test & right_train)
        left_train = set(frame.loc[frame[f"{left}_label"].notna()
                                   & frame.split.isin(["train", "val"]), "subject_id"])
        right_test = set(frame.loc[frame[f"{right}_label"].notna()
                                   & frame.split.eq("test"), "subject_id"])
        cross[f"{right}.test n {left}.train"] = len(right_test & left_train)
    report["cross_task_contamination"] = cross
    return report


def extend(stay_list: Path, out: Path, tier: str, seed: int) -> None:
    """Give the patients of a wider cohort a split, never moving an existing one.

    Added 2026-09-25, when the monitor cohort stopped being rooted in FIDDLE's
    populations (all MetaVision stays with a monitor record). The new patients get
    the same rule as everyone else - FIDDLE's partition if another of their stays
    had one, else mimic3-benchmarks' testset.csv, else the seeded hash - because
    ``build`` decides per subject from subject-level facts only. That claim is
    checked, not assumed: the tier cohort plus the new stays is rebuilt from
    scratch and every existing row must come out unchanged.
    """
    existing = pd.read_csv(out)
    wanted = set(pd.read_parquet(stay_list, columns=["subject_id"]).subject_id)
    new = sorted(wanted - set(existing.subject_id))
    all_stays = pd.read_csv(RAW_DIR / "cohort" / "cohort_all_stays.csv")
    tier_cohort = pd.read_csv(RAW_DIR / "cohort" / f"cohort_tier_{tier}.csv")
    wider = pd.concat([tier_cohort, all_stays[all_stays.subject_id.isin(new)]],
                      ignore_index=True)
    rebuilt = build(wider, seed)
    check = existing.merge(rebuilt, on="subject_id", suffixes=("", "_rebuilt"))
    moved = (check.split != check.split_rebuilt) | (check.split_source != check.split_source_rebuilt)
    if len(check) != len(existing) or moved.any():
        raise SystemExit(f"{int(moved.sum())} existing patients would change side - not writing")
    added = rebuilt[rebuilt.subject_id.isin(new)]
    pd.concat([existing, added], ignore_index=True).to_csv(out, index=False)
    print(f"{len(existing):,} existing patients unchanged; added {len(added):,}: "
          f"{added.split.value_counts().to_dict()} by source "
          f"{added.split_source.value_counts().to_dict()}; wrote {out}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tier", default="C", choices=["A", "B", "C"],
                        help="Widest tier the split must cover. C by default: "
                             "the models train on C and are compared on B, so "
                             "the partition has to span C.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--out", type=Path, default=RAW_DIR / "cohort" / "splits.csv")
    parser.add_argument("--extend", type=Path, metavar="MATCHED_RECORDS",
                        help="append the patients of this stay list (any parquet with "
                             "subject_id) that the split file does not have yet")
    args = parser.parse_args()

    if args.extend:
        extend(args.extend, args.out, args.tier, args.seed)
        return

    cohort = pd.read_csv(RAW_DIR / "cohort" / f"cohort_tier_{args.tier}.csv")
    splits = build(cohort, args.seed)
    splits.to_csv(args.out, index=False)

    counts = splits.split.value_counts()
    print(f"tier {args.tier}: {len(cohort):,} stays / {len(splits):,} patients")
    print(f"  {counts.to_dict()}")
    print(f"  by source: {splits.split_source.value_counts().to_dict()}")
    print(f"  wrote {args.out}")

    if args.audit:
        report = audit(cohort, splits)
        (args.out.with_suffix(".audit.json")).write_text(json.dumps(report, indent=2))
        print(f"\naudit")
        print(f"  stays with no split           : {report['unassigned_stays']}")
        print(f"  subjects on multiple sides    : {report['subject_id_on_multiple_sides']}")
        print(f"  admissions on multiple sides  : {report['hadm_id_on_multiple_sides']}")
        worst = max(report["cross_task_contamination"].values())
        print(f"  cross-task test/train overlap : {worst} (max over all task pairs)")
        print()
        for task, parts in report["per_task"].items():
            row = "  ".join(f"{k} {v['stays']:,} ({v['prevalence']:.3f})"
                            for k, v in sorted(parts.items()))
            print(f"  {task:14s} {row}")


if __name__ == "__main__":
    main()
