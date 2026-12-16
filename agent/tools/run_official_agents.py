#!/usr/bin/env python
"""Run both agent arms on the official test windows, longest first. B.Sc. official run (2026-11-18).

    python tools/run_official_agents.py --k 3 --dry-run                 # the queue, nothing runs
    VLLM_API_KEY=... python tools/run_official_agents.py --k 3 --parallel 16 --hours 11

Development and pilot runs go to validation patients, never to test windows before the freeze:

    python tools/run_official_agents.py --set ../oracle/runs/official_v2_val --first 1 --k 1 --dry-run
    VLLM_API_KEY=... python tools/run_official_agents.py --set ../oracle/runs/official_v2_val --first 20 --k 3

Post hoc ablation (PLAN_ABLATION.md, 2026-12-11): arms R (the model's reading without the explanation) and E (the
explanation only) on the same windows, in their own folder; the arms shown the model are run_mimic.READINGS:

    python tools/run_official_agents.py --k 3 --arms RE --outdir ablation_v1_qwen4 --dry-run

Probe runs of a model (2026-12-07: Qwen4-35B-A3B and MedGemma 2) on chosen validation windows, one folder per model:

    VLLM_API_KEY=... python tools/run_official_agents.py --set ../oracle/runs/official_v2_val \
        --only p004:150,p014:750 --outdir probe_qwen4

The model is the one the server serves (GET /v1/models): VLLM_MODEL, if set, must be among them, otherwise the
served one is taken. A run counts as done only if it was made with that model, so two models never mix in a folder.

The sets are the v2 ones since 2026-12-06 (Oracle v9 labels, protocol/oracle_freeze_v2.json): official_v2_test_agent
for the test, official_v2_val for validation. They hold the same patients, aliases and windows as the v1 sets they
were rebuilt from, so the test's draw order still comes from oracle/runs/official_v1_test/official_plan.json
(protocol/sampling_v1.json; the plan holds no labels): all 100 patients, the first k agent windows in draw order,
k = 3/2/1 fixed after the RTX PRO 6000 pilot. A set without agent windows in a plan (validation, train) offers each
patient's labelled windows in time order, and --first n takes its first n patients in draw order (pilots only). Arm B reads the official LightGBM deterioration model's
table, the one fixed path in agent/src/mimic_vitals_model.py (no option since 2026-12-03). Every window runs in arm A
and arm B with the same command as tools/run_status_batch.py (run_mimic.py: 10 steps, 30 tool calls; the boundary,
the window and nobody on the line are fixed there).

Queue order: the latest windows first (the cutoff in minutes since ICU admission stands in for the record the
agent reads, so for its context and GPU time), the two arms of a window next to each other. The long runs then
overlap with everything else instead of finishing alone on an otherwise idle, billed GPU, and an early stop
leaves whole pairs. A window counts only with both arms done. --hours stops new launches after that many hours
(the running ones finish), so a session ends inside the IU VM's 12-hour cap. A rerun skips finished windows.
The plan and manifest hold no labels; nothing here reads Oracle output.

A run that fails technically - it stops with an error, or it ends without an answer that can be read - is repeated
once, automatically (2026-12-03; the thesis says so in 3.6). The failed attempt's output, log and trace move to
<outdir>/failed/ with an _attempt1 suffix, and the second attempt records attempt 2 in its metadata. A run that fails
twice stays failed and is listed in <outdir>/failed_runs.json, excluded and counted.
"""
import argparse
import ast
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

PORT = Path(__file__).resolve().parents[1]
ROOT = PORT.parent
AGENT_PY = PORT / ".venv-wfdb/bin/python"

parser = argparse.ArgumentParser()
parser.add_argument("--set", type=Path, default=ROOT / "oracle/runs/official_v2_test_agent")
parser.add_argument("--k", type=int, default=None, choices=(1, 2, 3), help="agent windows per patient")
parser.add_argument("--arms", default="AB")
parser.add_argument("--parallel", type=int, default=16)
parser.add_argument("--max-steps", type=int, default=10, help="as tools/run_status_batch.py")
parser.add_argument("--max-tool-calls", type=int, default=30, help="tool calls per run before the forced close")
parser.add_argument("--hours", type=float, default=None, help="no new launches after this many hours")
parser.add_argument("--first", type=int, default=None, help="only the first n patients in draw order (pilots)")
parser.add_argument("--outdir", default=None, help="default: official_v2 for the test set, else the set's name")
parser.add_argument("--provider", default="vllm", choices=("vllm",))
parser.add_argument("--only", default=None,
                    help="probe runs: alias:cutoff pairs, comma-separated (an alias prefix such as p004 will do); "
                         "only labelled windows; instead of --first/--k")
parser.add_argument("--dry-run", action="store_true")
args = parser.parse_args()
if (args.k is None) == (args.only is None):
    parser.error("give either --k (official and validation runs) or --only (probe runs)")
# The arms shown the deterioration model's reading (B, and the ablation's R and E): the keys of run_mimic.READINGS,
# read from its source like the prompt version below, so the arm letters live in one place.
_tree = ast.parse((PORT / "src/runs/run_mimic.py").read_text())
SHOWN_ARMS = next(tuple(ast.literal_eval(key) for key in node.value.keys) for node in _tree.body
                  if isinstance(node, ast.Assign) and [getattr(t, "id", None) for t in node.targets] == ["READINGS"])
if set(args.arms) - {"A", *SHOWN_ARMS} or len(set(args.arms)) != len(args.arms):
    parser.error(f"--arms {args.arms}: single letters, each once, of A{''.join(SHOWN_ARMS)}")

args.set = args.set.resolve()
if args.set.name.startswith("official_v1"):
    sys.exit(f"{args.set.name}: the official sets are the v2 ones since 2026-12-06 (Oracle v9 labels); "
             f"use {args.set.name.replace('official_v1', 'official_v2')}")
# The test plan fixes the agent windows (draw order). The v2 test set was rebuilt from the v1 one with the same
# patients, aliases and windows, so its plan is the v1 test plan; checked below against the v2 manifest.
PLAN_OF = {"official_v2_test_agent": ROOT / "oracle/runs/official_v1_test/official_plan.json"}
plan_path = PLAN_OF.get(args.set.name, args.set / "official_plan.json")
plan = json.loads(plan_path.read_text()) if plan_path.exists() else {}
patients = json.loads((args.set / "manifest.json").read_text())["patients"]
stay_of = {p["alias"]: int(p["icustay_id"]) for p in patients}
# Other sets (validation, train) offer their labelled windows in time order.
windows_of = plan.get("agent_windows") or {p["alias"]: [f"w{e:05d}" for e in p["window_ends_min"]] for p in patients}
if plan.get("agent_windows"):
    labelled = {p["alias"]: sorted(int(e) for e in p["window_ends_min"]) for p in patients}
    assert labelled == {a: sorted(int(w[1:]) for w in ws) for a, ws in windows_of.items()}, \
        f"{plan_path} and {args.set.name}/manifest.json disagree on the agent windows"
order = [p["alias"] for p in patients if p["alias"] in windows_of]          # manifest order = draw order
if args.first:
    order = order[:args.first]
only = []
if args.only:
    for pair in args.only.split(","):
        prefix, cutoff = pair.strip().split(":")
        hits = [a for a in order if a == prefix or a.startswith(prefix + "_")]
        if len(hits) != 1:
            sys.exit(f"--only {pair}: {len(hits)} patients match {prefix!r} in {args.set.name}")
        if f"w{int(cutoff):05d}" not in windows_of[hits[0]]:
            sys.exit(f"--only {pair}: not a labelled window of {hits[0]} ({', '.join(windows_of[hits[0]])})")
        only.append((int(cutoff), hits[0]))
args.outdir = args.outdir or ("official_v2" if args.set.name == "official_v2_test_agent" else args.set.name)
OUT = PORT / "src/raw/evaluable_outputs" / args.outdir
TRACES = PORT / f"src/raw/traces_{args.outdir}"
CURRENT = re.search(r'^STATUS_PROMPT_VERSION\s*=\s*"([^"]+)"',
                    (PORT / "src/status_assessment.py").read_text(), flags=re.M).group(1)
DEFAULT_MODEL = re.search(r'^VLLM_MODEL: str = os.getenv\("VLLM_MODEL", "([^"]+)"\)',
                          (PORT / "src/config.py").read_text(), flags=re.M).group(1)


def served_models():
    """The model names the vLLM server behind the tunnel serves (OpenAI-compatible GET /v1/models)."""
    import urllib.request
    base = os.environ.get("VLLM_BASE_URL", "http://127.0.0.1:8000/v1").rstrip("/")
    req = urllib.request.Request(base + "/models", headers={"Authorization": f"Bearer {os.environ['VLLM_API_KEY']}"})
    with urllib.request.urlopen(req, timeout=20) as reply:
        return [m["id"] for m in json.load(reply)["data"]]


# The model: the one the server serves. VLLM_MODEL, if set, must be among the served ones; a dry run, which needs no
# server, takes VLLM_MODEL or config's default.
MODEL = os.environ.get("VLLM_MODEL") or DEFAULT_MODEL
if not args.dry_run and args.provider == "vllm":
    if not os.environ.get("VLLM_API_KEY"):
        sys.exit("set VLLM_API_KEY to the key vllm serve was started with")
    try:
        served = served_models()
    except OSError as exc:
        sys.exit(f"no vLLM server behind the tunnel ({exc}); tools/vllm_session.sh start first")
    if os.environ.get("VLLM_MODEL"):
        if MODEL not in served:
            sys.exit(f"VLLM_MODEL={MODEL}, but the server serves {served}")
    elif len(served) == 1:
        MODEL = served[0]
    else:
        sys.exit(f"the server serves {served}: set VLLM_MODEL to one of them")
# The one table arm B reads, taken from the tool module itself (stdlib imports only), so there is no second path.
sys.path.insert(0, str(PORT / "src"))
from mimic_vitals_model import PREDICTIONS as MODEL_TABLE  # noqa: E402
MAX_ATTEMPTS = 2


def output(stay, cutoff, arm):           # run_mimic's naming
    return OUT / f"case_{stay}_realistic_t{cutoff}_status_none{'' if arm == 'A' else '_arm' + arm}.json"


def trace_of(stay, cutoff, arm):        # run_mimic's trace name
    return TRACES / f"case_{stay}_realistic_t{cutoff}_status_none{'' if arm == 'A' else '_arm' + arm}.jsonl"


def finished(path):
    """A run counts once it was made with the current prompt and holds an answer that can be read."""
    try:
        meta = json.loads(path.read_text())["metadata"]
    except (OSError, ValueError, KeyError):
        return False
    return ((meta.get("status_prompt_provenance") or {}).get("status_prompt_version") == CURRENT
            and meta.get("model") == MODEL and meta.get("answered", True))


jobs = ([(cutoff, alias, arm) for cutoff, alias in only for arm in sorted(args.arms, reverse=True)] if only else
        [(int(w[1:]), alias, arm) for alias in order for w in windows_of[alias][:args.k]
         for arm in sorted(args.arms, reverse=True)])
jobs.sort(key=lambda j: (-j[0], j[1], j[2] != "B"))         # latest first, B then A of one window
todo = [j for j in jobs if not finished(output(stay_of[j[1]], j[0], j[2]))]
print(f"{args.set.name}: " + (f"{len(only)} chosen windows" if only else f"{len(order)} patients x {args.k} windows")
      + f" x {len(args.arms)} arms = {len(jobs)} runs, {len(jobs) - len(todo)} done, {len(todo)} to run; "
      f"prompt {CURRENT}, model {MODEL} -> {OUT}", flush=True)
readable = set()
shown = [arm for arm in args.arms if arm in SHOWN_ARMS]
if shown:      # an arm shown the model without a reading would test nothing: check the table covers every window
    who = f"arm{'s' if len(shown) > 1 else ''} {', '.join(shown)}"
    if not MODEL_TABLE.exists():
        sys.exit(f"{who} needs the model table {MODEL_TABLE} (run lightgbm_deterioration_model/LightGBM_Deterioration_Model.ipynb)")
    import pandas as pd
    table = pd.read_parquet(MODEL_TABLE, columns=["alias", "end_min"])
    readable = {(a.split("/")[-1], int(e)) for a, e in zip(table.alias, table.end_min)
                if a.split("/")[0] == args.set.name}
    missing = sorted({(a, c) for c, a, arm in jobs if arm in SHOWN_ARMS} - readable)
    print(f"{who}: model table {MODEL_TABLE} covers {len(jobs) // len(args.arms) - len(missing)} of "
          f"{len(jobs) // len(args.arms)} windows" + (f"; no reading for {missing[:6]}" if missing else ""), flush=True)
if args.dry_run:
    for cutoff, alias, arm in todo[:12]:
        print(f"  t={cutoff:5d}  {alias:14s} stay {stay_of[alias]}  arm {arm}"
              + ("" if arm not in SHOWN_ARMS else "  (reading)" if (alias, cutoff) in readable else "  (NO reading)"))
    print("  ..." if len(todo) > 12 else "", flush=True)
    sys.exit(0)
OUT.mkdir(parents=True, exist_ok=True)
TRACES.mkdir(parents=True, exist_ok=True)
LOG = OUT / "official_agents.log"
env = {**os.environ, "MIRA_MIMIC_PROVIDER": args.provider, "MIRA_MIMIC_OUTPUT_DIR": str(OUT),
       "MIRA_MIMIC_TRACES_DIR": str(TRACES), "VLLM_MODEL": MODEL}
env.setdefault("MIRA_MIMIC_REQUEST_TIMEOUT", "1800")


def say(*parts):
    line = f"[{datetime.now():%F %T}] " + " ".join(str(p) for p in parts)
    print(line, flush=True)
    with LOG.open("a") as f:
        f.write(line + "\n")


def set_aside(stay, cutoff, arm, attempt):
    """Move a failed attempt's output, log and trace to <outdir>/failed/, so the retry starts clean and the
    failure stays on record."""
    failed = OUT / "failed"
    failed.mkdir(exist_ok=True)
    for path in (output(stay, cutoff, arm), OUT / f"run_{stay}_t{cutoff}_arm{arm}.log", trace_of(stay, cutoff, arm)):
        if path.exists():
            path.rename(failed / f"{path.stem}_attempt{attempt}{path.suffix}")


def failure_reason(stay, cutoff, arm, attempt):
    """Why a set-aside attempt failed (2026-12-07), from what it left in <outdir>/failed/: the last error its trace
    recorded (a context overflow is vLLM's 400 with the token counts), else an output without a readable answer, else
    the last line of its log (a traceback ends there)."""
    failed, tag = OUT / "failed", f"_attempt{attempt}"
    trace = failed / f"{trace_of(stay, cutoff, arm).stem}{tag}.jsonl"
    try:
        errors = [e for e in map(json.loads, trace.read_text().splitlines()) if e.get("event") == "error"]
    except (OSError, ValueError):
        errors = []
    if errors:
        return f"{errors[-1].get('error_type')}: {' '.join(str(errors[-1].get('detail', '')).split())[:240]}"
    try:
        meta = json.loads((failed / f"{output(stay, cutoff, arm).stem}{tag}.json").read_text())["metadata"]
        if not meta.get("answered", True):
            return "no readable answer" + (f" (forced close: {meta['forced_finish']})" if meta.get("forced_finish") else "")
    except (OSError, ValueError, KeyError):
        pass
    try:
        lines = [l for l in (failed / f"run_{stay}_t{cutoff}_arm{arm}{tag}.log").read_text().splitlines() if l.strip()]
        return lines[-1].strip()[:240] if lines else "empty log"
    except OSError:
        return "nothing recorded"


FAILED_LIST = OUT / "failed_runs.json"
failed_runs = json.loads(FAILED_LIST.read_text()) if FAILED_LIST.exists() else []
attempts = {}
started_at, running = time.time(), {}
say(f"start: {args.set.name}, {len(todo)} runs, {args.parallel} in parallel, "
    + (f"only {args.only}" if only else f"k={args.k}") + f", hours={args.hours}, model {MODEL}, "
    + (f"{who} table {MODEL_TABLE}" if shown else f"arm B table {MODEL_TABLE}"))
while todo or running:
    for job, (proc, t0) in list(running.items()):
        if proc.poll() is None:
            continue
        del running[job]
        cutoff, alias, arm = job
        ok = finished(output(stay_of[alias], cutoff, arm))
        attempt = attempts[job]
        say(f"{'done' if ok else 'FAIL'} {alias} t={cutoff} arm {arm} attempt {attempt} in "
            f"{(time.time() - t0) / 60:.1f} min" + ("" if ok else f" (exit {proc.returncode})"))
        if not ok:
            set_aside(stay_of[alias], cutoff, arm, attempt)
            reason = failure_reason(stay_of[alias], cutoff, arm, attempt)
            say(f"  reason: {reason}")
            if attempt < MAX_ATTEMPTS:
                todo.insert(0, job)                       # the retry goes first, so the pair completes
                say(f"retry {alias} t={cutoff} arm {arm} (attempt {attempt + 1} of {MAX_ATTEMPTS})")
            else:
                failed_runs.append({"alias": alias, "icustay_id": stay_of[alias], "cutoff": cutoff, "arm": arm,
                                    "attempts": attempt, "exit": proc.returncode, "reason": reason,
                                    "at": datetime.now().isoformat(timespec="seconds")})
                FAILED_LIST.write_text(json.dumps(failed_runs, indent=1))
                say(f"EXCLUDED {alias} t={cutoff} arm {arm}: failed {attempt} times (listed in {FAILED_LIST.name})")
    out_of_time = args.hours is not None and time.time() - started_at > args.hours * 3600
    while todo and len(running) < args.parallel and not out_of_time:
        cutoff, alias, arm = job = todo.pop(0)
        stay = stay_of[alias]
        attempts[job] = attempts.get(job, 0) + 1
        log = open(OUT / f"run_{stay}_t{cutoff}_arm{arm}.log", "w")
        cmd = [str(AGENT_PY), "src/runs/run_mimic.py", str(stay), "--cutoff", str(cutoff),
               "--max-steps", str(args.max_steps), "--max-tool-calls", str(args.max_tool_calls), "--arm", arm]
        running[job] = (subprocess.Popen(cmd, cwd=PORT, env={**env, "MIRA_RUN_ATTEMPT": str(attempts[job])},
                                         stdout=log, stderr=subprocess.STDOUT), time.time())
        say(f"start {alias} t={cutoff} arm {arm}" + (f" attempt {attempts[job]}" if attempts[job] > 1 else "")
            + f" ({len(running)} running, {len(todo)} waiting)")
        time.sleep(2)
    if out_of_time and todo and not running:
        say(f"--hours {args.hours} reached: {len(todo)} runs not started; rerun to continue")
        break
    time.sleep(10)
pairs = sum(all(finished(output(stay_of[a], c, arm)) for arm in args.arms)
            for c, a in {(c, a) for c, a, _ in jobs})
say(f"finished: {pairs} of {len(jobs) // len(args.arms)} windows have both arms")
