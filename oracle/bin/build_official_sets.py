#!/usr/bin/env python
"""Draw one official set from protocol/sampling_v1.json and build its payloads. No model call, no cost.

    python oracle/bin/build_official_sets.py --set test
    python oracle/bin/build_official_sets.py --set val
    python oracle/bin/build_official_sets.py --set train
    python oracle/bin/build_official_sets.py --set val --limit 2 --out oracle/runs/_dryrun_official   # timing only
    python oracle/bin/build_official_sets.py --set test --extend      # protocol raised the patient count (80 -> 100, 100 -> 300)

Every random choice comes from the protocol file (master seed + one stream per choice), so the same
command draws the same patients and windows every time. Windows: the 2-hour grid of monitored 30-minute
windows (start a multiple of 120 min after ICU admission, >= 15 monitored minutes); test takes all of
them, val/train a fixed number at random. For the test set the plan also fixes the agents' 3 windows per
patient, their patient order and the 20 % Oracle retest, in <out>/official_plan.json, and copies the retest
patients' inputs into their own run directory (protocol: test_extras.retest_out). That file and the
labels are MIMIC-derived and stay under runs/ (untracked).
"""
import argparse
import datetime
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

GOLD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GOLD / "src"))
from icu_gold.contract import write_json  # noqa: E402
from icu_gold.extract import build, connect, monitored_window_ends, realicu_windows, stay_rows  # noqa: E402

PROTOCOL = GOLD / "protocol" / "sampling_v1.json"
CELLS = {"D_short": "died in the ICU, stay under 96 h", "D_long": "died in the ICU, stay 96 h or longer",
         "S_short": "survived the ICU, stay under 96 h", "S_long": "survived the ICU, stay 96 h or longer"}

parser = argparse.ArgumentParser()
parser.add_argument("--set", choices=("test", "val", "train"), required=True)
parser.add_argument("--out", type=Path, default=None, help="default: the protocol's directory for the set")
parser.add_argument("--limit", type=int, default=None, help="build only the first n drawn patients (timing)")
parser.add_argument("--extend", action="store_true",
                    help="the protocol now draws more patients than the existing set holds (test 80 -> 100 on "
                         "2026-11-20, 100 -> 300 on 2026-12-08): build only the added ones (aliases continue from the "
                         "last), leave the built patients and any labels untouched, redraw the plan and - if it holds "
                         "no label - the retest (a labelled retest is kept as drawn)")
args = parser.parse_args()

protocol = json.loads(PROTOCOL.read_text())
protocol_sha = hashlib.sha256(PROTOCOL.read_bytes()).hexdigest()
spec = protocol["sets"][args.set]
seed, streams = protocol["master_seed"], protocol["streams"]
out = (args.out or GOLD / spec["out"]).resolve()
existing = None
if args.extend:
    if args.set != "test" or args.out is not None or args.limit:
        sys.exit("--extend is for the official test set only")
    existing = json.loads((out / "manifest.json").read_text())
elif (out / "manifest.json").exists() and args.out is None:
    sys.exit(f"{out} already exists: the official draw is made once")


def rng(stream, key=0):
    return np.random.default_rng([seed, streams[stream], int(key)])


def grid_ends(stay) -> list[int]:
    """End minutes of the stay's monitored 2-hour-grid windows, in time order."""
    los_min = float(stay["los_h"]) * 60.0
    death_min = None if pd.isna(stay["death_h"]) else float(stay["death_h"]) * 60.0
    stop_min = min(x for x in (los_min, death_min) if x is not None)
    covered = monitored_window_ends(stay["icustay_id"])
    return [w["end_min"] for w in realicu_windows(los_min, stop_min)
            if w["start_min"] % 120 == 0 and w["end_min"] in covered]


pool = pd.read_parquet(GOLD / "runs" / "pool_eligible_v7.parquet")
split = pool[pool.split == spec["split"]].sort_values("icustay_id").reset_index(drop=True)
order = rng(f"draw_{args.set}").permutation(len(split))
drawn = split.iloc[order[:spec["patients"]]]
if args.limit:
    drawn = drawn.head(args.limit)

old_ids, history = [], []
if existing is not None:
    old_plan = json.loads((out / "official_plan.json").read_text())
    old_ids = [int(i) for i in old_plan["drawn_icustay_ids"]]
    # (patients, date) of every build of the set; plans before 2026-12-08 kept one extension as extended_from/_on
    history = old_plan.get("extensions") or (
        [{"patients": old_plan["extended_from"], "on": "2026-11-18"},
         {"patients": len(old_ids), "on": old_plan["extended_on"]}] if "extended_from" in old_plan
        else [{"patients": len(old_ids), "on": None}])
    if [int(i) for i in drawn.icustay_id[:len(old_ids)]] != old_ids:
        sys.exit("--extend: the protocol's draw no longer starts with the built patients")
    if len(drawn) <= len(old_ids):
        sys.exit(f"--extend: the protocol draws {len(drawn)}, the set already holds {len(old_ids)}")

con = connect()
rows = stay_rows(con, drawn.icustay_id.tolist()).merge(drawn[["icustay_id", "cell"]], on="icustay_id")
rows = rows.set_index("icustay_id").loc[drawn.icustay_id].reset_index()     # keep the draw order
cohort, plan_windows = [], {}
for stay in rows.to_dict("records"):
    ends = grid_ends(stay)
    if spec["windows"] != "all grid windows" and len(ends) > spec["windows"]:
        pick = rng(f"windows_{args.set}", stay["icustay_id"]).choice(len(ends), spec["windows"], replace=False)
        ends = sorted(ends[i] for i in pick)
    if not ends:
        continue
    plan_windows[int(stay["icustay_id"])] = ends
    cohort.append({**stay, "stratum": stay["cell"], "stratum_description": CELLS[stay["cell"]],
                   "window_ends_min": ends})

selection = (f"official sampling v1 ({PROTOCOL.relative_to(GOLD)}, sha256 {protocol_sha[:16]}): "
             f"{args.set}, simple random {spec['patients']} of {len(split)} {spec['split']}-split stays, "
             f"windows: {spec['windows']} of the monitored 2-hour grid")
if existing is None:
    manifest = build(out, window_scheme="realicu", annotate_windows="explicit", cohort=cohort,
                     selection=selection, selection_seed=seed, skip_oversize=True, monitored_only=True)
else:
    # Only the added stays are built, in a scratch folder, numbered on from the last alias; then moved in.
    old_by_id = {int(p["icustay_id"]): p for p in existing["patients"]}
    for p in existing["patients"]:          # the built patients' windows must come out the same
        if p["window_ends_min"] != plan_windows.get(int(p["icustay_id"])):
            sys.exit(f"--extend: {p['alias']} would get other windows than it was built with")
    added = [c for c in cohort if int(c["icustay_id"]) not in old_by_id]
    tmp = out.parent / f"{out.name}_extend_tmp"
    if tmp.exists():
        sys.exit(f"{tmp} exists from an aborted extension; look at it and remove it first")
    new = build(tmp, window_scheme="realicu", annotate_windows="explicit", cohort=added, selection=selection,
                selection_seed=seed, skip_oversize=True, monitored_only=True,
                alias_start=len(existing["patients"]) + 1, alias_digits=2)
    for p in new["patients"]:
        if (out / p["alias"]).exists():
            sys.exit(f"{out / p['alias']} exists")
        shutil.move(str(tmp / p["alias"]), str(out / p["alias"]))
    shutil.rmtree(tmp)
    history = history + [{"patients": len(existing["patients"]) + len(new["patients"]),
                          "last_alias": new["patients"][-1]["alias"].split("_")[0],
                          "on": datetime.date.today().isoformat()}]
    steps, first = [], 1
    for i, h in enumerate(history):      # an oversize stay skipped at the draw keeps its alias number unused
        last = int((h.get("last_alias") or f"p{h['patients']}")[1:])
        steps.append(f"p{first:02d}-p{last:02d} {'built' if i == 0 else 'added'} {h['on']}")
        first = last + 1
    manifest = {**existing, "selection": selection + f" ({', '.join(steps)}; added by --extend)",
                "patients": existing["patients"] + new["patients"],
                "skipped_oversize": existing.get("skipped_oversize", []) + new.get("skipped_oversize", [])}
    write_json(out / "manifest.json", manifest)
built = manifest["patients"]
alias_of = {int(p["icustay_id"]): p["alias"] for p in built}

plan = {"protocol": str(PROTOCOL.relative_to(GOLD)), "protocol_sha256": protocol_sha, "set": args.set,
        **({"extensions": history} if existing is not None else {}),
        "limit": args.limit, "drawn_icustay_ids": [int(i) for i in drawn.icustay_id],
        "built": len(built), "windows": sum(len(p["window_ends_min"]) for p in built),
        "skipped_oversize": manifest.get("skipped_oversize", [])}
if args.set == "test":
    extras = protocol["test_extras"]
    aliases = [alias_of[i] for i in plan_windows if i in alias_of]
    agent = {}
    for icu, ends in plan_windows.items():
        if icu not in alias_of:
            continue
        k = min(extras["agent_windows_per_patient"], len(ends))
        pick = rng("agent_windows", icu).choice(len(ends), k, replace=False)
        agent[alias_of[icu]] = [f"w{ends[i]:05d}" for i in pick]     # draw order: with k windows the agents take the first k
    order_ = [aliases[i] for i in rng("agent_order").permutation(len(aliases))]
    # The retest gets its own run directory with nothing but the retest patients' inputs, so the
    # Oracle answers afresh (no job/ to reuse) and an aborted retest still resumes inside it.
    rdir = GOLD / extras["retest_out"] if args.out is None else None
    kept = None
    if rdir is not None and rdir.exists() and existing is not None:
        # labelled in v1 or in its v2 rebuild (build_official_v2.py, the Oracle of record since 2026-12-04)
        labelled = [p for d in (rdir, rdir.parent / rdir.name.replace("official_v1_", "official_v2_")) if d.exists()
                    for p in d.iterdir() if p.is_dir() and (any(p.glob("annotation*")) or (p / "job").exists())]
        if labelled:        # its windows carry Oracle requests: the retest stays as drawn (2026-12-08, 100 -> 300)
            kept = sorted(old_plan["retest_aliases"])
            print(f"--extend: the retest already has Oracle requests ({len(labelled)} patients); kept as drawn")
        else:
            shutil.rmtree(rdir)
    if kept is not None:
        retest = kept
    else:
        n_retest = round(extras["retest_share"] * len(aliases))
        retest = sorted(aliases[i] for i in rng("retest").choice(len(aliases), n_retest, replace=False))
    plan.update(agent_windows=agent, agent_patient_order=order_, retest_aliases=retest)
    if rdir is not None and kept is None:
        if rdir.exists():
            sys.exit(f"{rdir} already exists")
        rdir.mkdir(parents=True)
        for alias in retest:
            shutil.copytree(out / alias, rdir / alias, ignore=shutil.ignore_patterns("job", "annotation*", "targets*"))
        write_json(rdir / "manifest.json", {**manifest, "patients": [p for p in built if p["alias"] in retest],
                                            "retest_of": str(out.relative_to(GOLD))})
    if rdir is not None:
        plan["retest_out"] = extras["retest_out"]
write_json(out / "official_plan.json", plan)
print(f"{args.set}: {len(built)} patients, {plan['windows']} windows, "
      f"{len(plan['skipped_oversize'])} oversize -> {out}")
