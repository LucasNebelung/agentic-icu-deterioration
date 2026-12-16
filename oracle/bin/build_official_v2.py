#!/usr/bin/env python
"""Rebuild the official sets as payload icu-gold-v4 for the frozen Oracle v9 (protocol/oracle_freeze_v2.json).

    python oracle/bin/build_official_v2.py                    # train, val, test_agent, then the test_agent retest
    python oracle/bin/build_official_v2.py --set val          # one set
    python oracle/bin/build_official_v2.py --set val --limit 3 --out /tmp/x   # timing only
    python oracle/bin/build_official_v2.py --extend           # test_agent: add the patients official_v1_test gained

Same patients, aliases and windows as runs/official_v1_<set> (drawn once by build_official_sets.py from
protocol/sampling_v1.json); only the payload changes, to the information-parity format the agent reads (decided
2026-12-02: every official set is relabelled; 2026-12-04: freeze and rebuild before the relabel). No draw, no model call,
no cost. Reads the v1 manifests only (aliases, stays, window ends), never a label. --extend (test 100 -> 300,
2026-12-08) builds only the test patients the v2 set lacks, straight from official_v1_test and its official_plan.json
agent windows (official_v1_test_agent, prompt v7, stays at its 100), and leaves the built patients and their Oracle
requests untouched; the retest is not touched. The retest gets its own directory
with copies of its patients' v2 inputs, as in v1, so the Oracle answers afresh. Stays over the prompt budget are kept
and flagged (prompt_over_budget), not dropped: dropping would change the drawn sets.
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

GOLD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GOLD / "src"))
from icu_gold.contract import VERSION_V4, format_prompt, write_json  # noqa: E402
from icu_gold.extract import build, connect, stay_rows  # noqa: E402

SETS = ("train", "val", "test_agent")
RETEST = ("test_agent_retest", "test_agent")        # (retest set, the set its inputs are copied from)
SPLIT = {"train": "train", "val": "val", "test_agent": "test"}      # protocol/sampling_v1.json sets[].split

parser = argparse.ArgumentParser()
parser.add_argument("--set", choices=(*SETS, RETEST[0]), default=None, help="default: all, retest last")
parser.add_argument("--out", type=Path, default=None, help="only with --set; default runs/official_v2_<set>")
parser.add_argument("--limit", type=int, default=None, help="only the first n patients (timing)")
parser.add_argument("--extend", action="store_true",
                    help="test_agent only: add the patients official_v1_test gained (100 -> 300, 2026-12-08)")
args = parser.parse_args()
if (args.out or args.limit) and not args.set:
    sys.exit("--out and --limit need --set")
if args.extend and (args.set not in (None, "test_agent") or args.out or args.limit):
    sys.exit("--extend is for runs/official_v2_test_agent only")


def v1(name):
    return json.loads((GOLD / "runs" / f"official_v1_{name}" / "manifest.json").read_text())


def build_set(name, out):
    if (out / "manifest.json").exists():
        sys.exit(f"{out} exists: the v2 sets are built once (remove it by hand if it holds no Oracle request)")
    old = v1(name)
    patients = old["patients"][:args.limit] if args.limit else old["patients"]
    rows = stay_rows(connect(), [int(p["icustay_id"]) for p in patients])
    by_id = {int(r["icustay_id"]): r for r in rows.to_dict("records")}
    cohort = [{**by_id[int(p["icustay_id"])], "alias": p["alias"], "stratum": p["stratum"],
               "stratum_description": p["stratum_description"],
               "window_ends_min": [int(x) for x in p["window_ends_min"]]} for p in patients]
    started = time.time()
    selection = (f"{old['selection']}; rebuilt as payload {VERSION_V4} for Oracle prompt v9 "
                 f"(protocol/oracle_freeze_v2.json): same patients, aliases and windows as runs/official_v1_{name}")
    manifest = build(out, window_scheme="realicu", annotate_windows="explicit", cohort=cohort, parity=True,
                     selection=selection, skip_oversize=False)
    for a, b in zip(patients, manifest["patients"]):
        assert (a["alias"], a["icustay_id"], a["window_ends_min"]) == (b["alias"], b["icustay_id"],
                                                                        b["window_ends_min"]), a["alias"]
        b["split"] = SPLIT[name]           # extract.build writes "train" for every stay; v1 kept that slip
    assert len(manifest["patients"]) == len(patients)
    manifest.update({k: old[k] for k in ("agent_windows_only", "note") if k in old})
    manifest["rebuilt_from"] = f"runs/official_v1_{name}"
    manifest["skipped_oversize_at_draw"] = old.get("skipped_oversize", [])
    manifest.pop("skipped_oversize", None)
    write_json(out / "manifest.json", manifest)
    sizes = sorted(p["prompt_characters"] for p in manifest["patients"])
    over = [p["alias"] for p in manifest["patients"] if p["prompt_over_budget"]]
    print(f"{name}: {len(sizes)} patients, {sum(len(p['window_ends_min']) for p in manifest['patients'])} windows, "
          f"prompt chars median {sizes[len(sizes) // 2]:,} max {sizes[-1]:,}, over budget {len(over)}, "
          f"{time.time() - started:.0f} s", flush=True)


def build_retest(out, source):
    name, of = RETEST
    if (out / "manifest.json").exists():
        sys.exit(f"{out} exists")
    aliases = [p["alias"] for p in v1(name)["patients"]]
    src = json.loads((source / "manifest.json").read_text())
    out.mkdir(parents=True)
    for alias in aliases:
        shutil.copytree(source / alias, out / alias, ignore=shutil.ignore_patterns("job", "annotation*", "targets*"))
    write_json(out / "manifest.json", {**src, "patients": [p for p in src["patients"] if p["alias"] in aliases],
                                       "retest_of": str(source.relative_to(GOLD)),
                                       "rebuilt_from": f"runs/official_v1_{name}"})
    print(f"{name}: {len(aliases)} patients copied from {source.name}", flush=True)


def extend_test_agent(out):
    """Build the test patients official_v1_test gained since the v2 set was built, on their agent windows."""
    existing = json.loads((out / "manifest.json").read_text())
    full = v1("test")
    plan = json.loads((GOLD / "runs" / "official_v1_test" / "official_plan.json").read_text())

    def agent_ends(alias):                  # the agent windows in time order, as official_v1_test_agent holds them
        return sorted(int(w[1:]) for w in plan["agent_windows"][alias])

    for p in existing["patients"]:          # the built patients must keep their windows
        if p["window_ends_min"] != agent_ends(p["alias"]):
            sys.exit(f"--extend: {p['alias']} would get other windows than it was built with")
    have = {p["alias"] for p in existing["patients"]}
    if [p["alias"] for p in full["patients"][:len(have)]] != [p["alias"] for p in existing["patients"]]:
        sys.exit("--extend: official_v1_test no longer starts with the built patients")
    added = [p for p in full["patients"] if p["alias"] not in have]
    if not added:
        sys.exit("--extend: nothing to add")
    # Without its minute table a stay's payload silently lacks the monitor (monitor_data.load_minutes builds a missing
    # table only where wfdb is installed): on 2026-12-08 the first build of p101-p300 went out like that.
    from icu_gold.monitor_data import MINUTES_DIR
    missing = [p["alias"] for p in added if not (MINUTES_DIR / f"{int(p['icustay_id'])}.parquet").exists()]
    if missing:
        sys.exit(f"--extend: no monitor minute table for {len(missing)} stays ({', '.join(missing[:5])} ...); first run "
                 "agent/.venv-wfdb/bin/python oracle/bin/build_monitor_minutes.py --runs official_v1_test")
    tmp = out.parent / f"{out.name}_extend_tmp"
    if tmp.exists():
        sys.exit(f"{tmp} exists from an aborted extension; look at it and remove it first")
    rows = stay_rows(connect(), [int(p["icustay_id"]) for p in added])
    by_id = {int(r["icustay_id"]): r for r in rows.to_dict("records")}
    cohort = [{**by_id[int(p["icustay_id"])], "alias": p["alias"], "stratum": p["stratum"],
               "stratum_description": p["stratum_description"], "window_ends_min": agent_ends(p["alias"])}
              for p in added]
    started = time.time()
    new = build(tmp, window_scheme="realicu", annotate_windows="explicit", cohort=cohort, parity=True,
                selection=existing["selection"], skip_oversize=False)
    assert [(p["alias"], p["window_ends_min"]) for p in new["patients"]] == \
        [(c["alias"], c["window_ends_min"]) for c in cohort]
    for p in new["patients"]:
        p["split"] = "test"
        if (out / p["alias"]).exists():
            sys.exit(f"{out / p['alias']} exists")
    for p in new["patients"]:
        shutil.move(str(tmp / p["alias"]), str(out / p["alias"]))
    shutil.rmtree(tmp)
    n_old, n_new = len(existing["patients"]), len(existing["patients"]) + len(new["patients"])
    write_json(out / "manifest.json", {
        **existing, "patients": existing["patients"] + new["patients"],
        "extensions": existing.get("extensions", []) + [{
            "patients": n_new, "on": time.strftime("%Y-%m-%d"),
            "added": f"{new['patients'][0]['alias']} .. {new['patients'][-1]['alias']} ({n_new - n_old})",
            "from": "runs/official_v1_test (manifest + official_plan.json agent_windows; protocol/sampling_v1.json "
                    "test 100 -> 300)"}]})
    over = [p["alias"] for p in new["patients"] if p["prompt_over_budget"]]
    print(f"test_agent: +{len(new['patients'])} patients -> {n_new}, "
          f"{sum(len(p['window_ends_min']) for p in new['patients'])} windows added, over budget {len(over)}, "
          f"{time.time() - started:.0f} s", flush=True)


def check(out):
    """Every saved payload reads back to the prompt its manifest names (what the freeze test pins)."""
    import hashlib
    for p in json.loads((out / "manifest.json").read_text())["patients"]:
        payload = json.loads((out / p["alias"] / "payload.json").read_text())
        assert payload["version"] == VERSION_V4, p["alias"]
        assert hashlib.sha256(format_prompt(payload).encode()).hexdigest() == p["prompt_sha256"], p["alias"]


if args.extend:
    target = GOLD / "runs" / "official_v2_test_agent"
    extend_test_agent(target)
    check(target)
elif args.set == RETEST[0]:
    target = args.out or GOLD / "runs" / f"official_v2_{RETEST[0]}"
    build_retest(target, GOLD / "runs" / f"official_v2_{RETEST[1]}")
    check(target)
elif args.set:
    target = args.out or GOLD / "runs" / f"official_v2_{args.set}"
    build_set(args.set, target)
    check(target)
else:
    for name in SETS:
        build_set(name, GOLD / "runs" / f"official_v2_{name}")
        check(GOLD / "runs" / f"official_v2_{name}")
    build_retest(GOLD / "runs" / f"official_v2_{RETEST[0]}", GOLD / "runs" / f"official_v2_{RETEST[1]}")
    check(GOLD / "runs" / f"official_v2_{RETEST[0]}")
print("done", flush=True)
