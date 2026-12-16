#!/usr/bin/env python
"""Annotate several patients at once on Vertex with the frozen Oracle (protocol/oracle_freeze_v2.json, prompt v9).

Usage: annotate_parallel.py JOB [JOB ...] [--parallel 6] [--first N] [--fresh] ...
  JOB is a run directory (every alias in its manifest) or RUNDIR:ALIAS.

Each patient is one ``annotate.py --only`` process. Its chunks stay sequential,
because later chunks carry the problem keys of earlier ones; up to --parallel
patients run side by side. A patient whose run fails is started again after a pause,
up to --retries times; finished requests are reused (runner._reusable), so a retry
only sends what is missing.

Cost cap (--max-eur, default 170 of the EUR 191.55 credit left on 2026-12-03): every --check seconds the net
cost of the official v2 runs (runs/official_v2_*) and the given run dirs is summed from the token counts in their
transport.json files (x1.05: billing was 1.1 % over the logged tokens on 2026-11-18); at the cap the running
patients are stopped - whole process group - and nothing new starts. The v1 runs (prompt v7, 2026-11-18/19) are
already paid out of the credit and no longer count.

Only payloads of the frozen version (icu-gold-v4) are sent, only on flex (decided 2026-12-01, to save cost). The v1
sets (payload v2, prompt v7, oracle_freeze_v1.json) are done.

Patients already annotated (annotation_run.json valid, targets derived) are skipped.
Per-patient output goes to <rundir>/<alias>/annotate.log.
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "src"))

parser = argparse.ArgumentParser()
parser.add_argument("jobs", nargs="+")
parser.add_argument("--parallel", type=int, default=10)
# The frozen teacher (protocol/oracle_freeze_v2.json) unless told otherwise; anything else is refused.
parser.add_argument("--model", default=None)
parser.add_argument("--effort", default=None)
parser.add_argument("--retries", type=int, default=2)
parser.add_argument("--retry-pause", type=int, default=120, help="seconds before a retry")
parser.add_argument("--check", type=int, default=300, help="seconds between cost checks")
parser.add_argument("--stagger", type=int, default=5, help="seconds between launches")
# Vertex (official B.Sc. labels): model, effort and tier come from the frozen setup in
# protocol/oracle_freeze_v2.json. --backend stays for the commands written with it.
parser.add_argument("--backend", choices=("vertex",), default="vertex")
parser.add_argument("--service-tier", default="flex", choices=("flex",),
                    help="vertex: flex only (oracle_freeze_v2.json); standard is refused")
parser.add_argument("--fresh", action="store_true", help="re-send every request (Oracle retest)")
parser.add_argument("--first", type=int, default=None,
                    help="only the first N patients of each run directory, in manifest (= draw) order; protocol/oracle_labelling_v1.json")
parser.add_argument("--max-eur", type=float, default=170.0,
                    help="vertex: stop everything once the official runs have cost this much (EUR, net)")
args = parser.parse_args()
FREEZE = json.loads((HERE.parent / "protocol" / "oracle_freeze_v2.json").read_text())
teacher = FREEZE["teacher"]
args.model = args.model or teacher["model"]
args.effort = args.effort or teacher["reasoning_effort"]
if (args.model, args.effort) != (teacher["model"], teacher["reasoning_effort"]):
    sys.exit(f"vertex: {args.model}/{args.effort} is not the frozen teacher "
             f"{teacher['model']}/{teacher['reasoning_effort']}")


def say(*parts):
    print(f"[{datetime.now():%F %T}]", *parts, flush=True)


def done(rundir, alias):
    run = rundir / alias / "annotation_run.json"
    return (run.exists() and json.loads(run.read_text()).get("status") == "valid"
            and (rundir / alias / "targets.json").exists())


jobs = []
for spec in args.jobs:
    path, _, alias = spec.partition(":")
    rundir = Path(path).resolve()
    manifest = json.loads((rundir / "manifest.json").read_text())
    if manifest.get("version") != FREEZE["prompt"]["payload_version"]:
        sys.exit(f"{rundir.name}: payload {manifest.get('version')} is not the frozen "
                 f"{FREEZE['prompt']['payload_version']} (oracle_freeze_v2.json)")
    aliases = [alias] if alias else [p["alias"] for p in manifest["patients"]]
    if args.first and not alias:
        aliases = aliases[:args.first]
    for a in aliases:
        if done(rundir, a):
            say(f"skip {rundir.name}/{a}: already annotated")
        else:
            jobs.append((rundir, a))


# Cost cap (2026-11-18: spending stays within the credit; EUR 191.55 left on 2026-12-03).
# Net EUR per million tokens in/out for Gemini 3.8 Flash, read off the billing of 2026-11-18 (the cost
# report shows twice this; the intro promotion halves it). WASTE: billing was 1.1 % over the tokens logged in the
# transports on the first official day (2026-11-19, 262 requests); 1.25 until then over-reported by ~24 %.
EUR_PER_M = {"flex": (0.337, 1.686), "standard": (0.674, 3.37)}
WASTE = 1.05
BUDGET_DIRS = ({Path(spec.partition(":")[0]).resolve() for spec in args.jobs}
               | {p.resolve() for p in (HERE.parent / "runs").glob("official_v2_*") if p.is_dir()})


def spent_eur():
    """What every official run (and the run dirs given) has cost so far, from the usage in each request's
    transport.json. Reads token counts only, never labels (the test labels stay sealed)."""
    total = 0.0
    for rundir in BUDGET_DIRS:
        for path in rundir.glob("*/job/*/transport.json"):
            try:
                transport = json.loads(path.read_text())
            except (OSError, ValueError):          # being written right now
                continue
            usage = transport.get("usage") or {}
            tier = "flex" if "FLEX" in str(transport.get("service_tier_used")).upper() else "standard"
            p_in, p_out = EUR_PER_M[tier]
            total += ((usage.get("input_tokens") or 0) * p_in + (usage.get("output_tokens") or 0) * p_out) / 1e6
    return total * WASTE


def start(rundir, alias):
    log = open(rundir / alias / "annotate.log", "a")
    log.write(f"\n=== {datetime.now():%F %T} start (attempt {attempts.get((rundir, alias), 0) + 1})\n")
    log.flush()
    return subprocess.Popen(
        [sys.executable, "-u", str(HERE / "annotate.py"), "--rundir", str(rundir),
         "--backend", args.backend, "--model", args.model, "--reasoning-effort", args.effort,
         "--windows-per-request", "3", "--only", alias]
        + (["--service-tier", args.service_tier] if args.service_tier else [])
        + (["--fresh"] if args.fresh else []),
        cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)


def stop(proc):
    try:
        os.killpg(proc.pid, signal.SIGTERM)       # annotate.py and its requests together
    except ProcessLookupError:
        pass


pending = [(0.0, job) for job in jobs]            # (not before, job)
running, attempts, outcome = {}, {}, {}
halted, next_check, why = False, 0.0, "budget"
say(f"{len(jobs)} patients, {args.parallel} in parallel, {args.model} {args.effort}")
say(f"budget: EUR {spent_eur():.2f} spent of EUR {args.max_eur:.0f} "
    f"({', '.join(sorted(d.name for d in BUDGET_DIRS))})")
while pending or running:
    now = time.time()
    for job, proc in list(running.items()):
        code = proc.poll()
        if code is None:
            continue
        del running[job]
        name = f"{job[0].name}/{job[1]}"
        if done(*job):
            outcome[job] = "valid"
            say(f"done  {name}")
        elif halted:
            outcome[job] = f"stopped ({why})"
        elif attempts[job] <= args.retries:
            say(f"retry {name} in {args.retry_pause}s (exit {code}, attempt {attempts[job]})")
            pending.append((now + args.retry_pause, job))
            next_check = 0.0                      # a failure may be the budget: look now
        else:
            outcome[job] = f"failed after {attempts[job]} attempts"
            say(f"FAIL  {name}: see {job[0] / job[1] / 'annotate.log'}")
    if now >= next_check and not halted:
        spent = spent_eur()
        say(f"EUR {spent:.2f} of {args.max_eur:.0f} | running {len(running)} pending {len(pending)}")
        next_check = now + args.check
        # A test patient has up to 19 requests, so at the cap the running ones stop too; only the
        # requests in flight are lost (<= --parallel x ~EUR 0.3), the finished ones are reused on rerun.
        if spent >= args.max_eur:
            say(f"stop: EUR {spent:.2f} >= --max-eur {args.max_eur:.0f} - stopping all patients")
            halted = True
            for proc in running.values():
                stop(proc)
            for _, job in pending:
                outcome[job] = f"not started ({why})"
            pending.clear()
    ready = [p for p in pending if p[0] <= now]
    while not halted and ready and len(running) < args.parallel:
        item = ready.pop(0)
        pending.remove(item)
        job = item[1]
        attempts[job] = attempts.get(job, 0) + 1
        running[job] = start(*job)
        say(f"start {job[0].name}/{job[1]} (attempt {attempts[job]})")
        time.sleep(args.stagger)
    time.sleep(15)

for rundir in sorted({job[0] for job in jobs}):
    subprocess.run([sys.executable, "-u", str(HERE / "annotate.py"), "--rundir", str(rundir),
                    "--targets-only"], cwd=ROOT, capture_output=True)
say("summary:", json.dumps({f"{j[0].name}/{j[1]}": outcome.get(j, "?") for j in jobs}, indent=1))
say("DONE")
