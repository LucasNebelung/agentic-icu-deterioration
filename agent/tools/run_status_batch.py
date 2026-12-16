#!/usr/bin/env python
"""Run the blinded status agent on several windows of one stay, a few at a time.

    VLLM_API_KEY=... python tools/run_status_batch.py <icustay_id> 150 270 510 --parallel 4
    VLLM_API_KEY=... python tools/run_status_batch.py <icustay_id> 510 --arm B      # with the deterioration model

Each window is one ``run_mimic.py`` process (its own trace) on the self-hosted model
behind the SSH tunnel (tools/vllm_session.sh), rendered to HTML when it finishes. A rerun skips windows
whose status JSON already exists - if it was made with the current status prompt. An older run is moved
to <outdir>/archive/<its prompt version>/ (with its trace) and run again.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

PORT = Path(__file__).resolve().parents[1]
ROOT = PORT.parent
OUT = PORT / "src/raw/evaluable_outputs/status"
AGENT_PY = PORT / ".venv-wfdb/bin/python"

parser = argparse.ArgumentParser()
parser.add_argument("stay", type=int)
parser.add_argument("cutoffs", type=int, nargs="+")
parser.add_argument("--parallel", type=int, default=4)
parser.add_argument("--max-steps", type=int, default=10)
parser.add_argument("--max-tool-calls", type=int, default=30)
parser.add_argument("--arm", default="A", choices=("A", "B"),
                    help="A: the eight reading tools; B: and the deterioration model")
parser.add_argument("--outdir", default=None,
                    help="write runs to evaluable_outputs/<OUTDIR> and traces to raw/traces_<OUTDIR> - a rerun "
                         "(retest, p90 availability) of a window that already has a run, which it must not replace")
parser.add_argument("--provider", default="vllm", choices=("vllm",),
                    help="vllm: the self-hosted model behind an SSH tunnel to the IU GPU (needs VLLM_API_KEY)")
args = parser.parse_args()
TRACES = PORT / "src/raw/traces"
if args.provider == "vllm":
    # Beside the earlier runs (status/), never over them: a run's file and trace names
    # carry no model, so a second model on the same window would replace the first.
    OUT, TRACES = PORT / "src/raw/evaluable_outputs/status_vllm", PORT / "src/raw/traces_vllm"
    OUT.mkdir(parents=True, exist_ok=True)
    if not os.environ.get("VLLM_API_KEY"):
        sys.exit("--provider vllm: set VLLM_API_KEY to the key vllm serve was started with")
if args.outdir:
    OUT, TRACES = PORT / "src/raw/evaluable_outputs" / args.outdir, PORT / f"src/raw/traces_{args.outdir}"
    OUT.mkdir(parents=True, exist_ok=True)
    TRACES.mkdir(parents=True, exist_ok=True)
LOG = OUT / f"batch_{args.stay}.log"


def say(*parts):
    line = f"[{datetime.now():%F %T}] " + " ".join(str(p) for p in parts)
    print(line, flush=True)
    with LOG.open("a") as f:
        f.write(line + "\n")


env = {**os.environ, "MIRA_MIMIC_PROVIDER": args.provider,
       "MIRA_MIMIC_OUTPUT_DIR": str(OUT), "MIRA_MIMIC_TRACES_DIR": str(TRACES)}
if args.provider == "vllm":
    # one long-context call on a single L40S can take minutes; 240 s is a flex-queue guard
    env.setdefault("MIRA_MIMIC_REQUEST_TIMEOUT", "1800")
SUFFIX = "_none" + ("" if args.arm == "A" else f"_arm{args.arm}")              # run_mimic's naming
output = lambda c: OUT / f"case_{args.stay}_realistic_t{c}_status{SUFFIX}.json"
# per window and arm: arm A and arm B of one stay may run side by side, and a shared name
# let the second batch truncate the first one's log (t=1230, 2026-10-01)
window_log = lambda c: OUT / f"batch_{args.stay}_t{c}{SUFFIX}.log"
CURRENT = re.search(r'^STATUS_PROMPT_VERSION\s*=\s*"([^"]+)"',
                    (PORT / "src/status_assessment.py").read_text(), flags=re.M).group(1)


def prompt_of(path):
    try:
        meta = json.loads(path.read_text())["metadata"]
    except (OSError, ValueError, KeyError):
        return None
    return (meta.get("status_prompt_provenance") or {}).get("status_prompt_version")


def retire(path):
    """Move a run from an earlier status prompt out of the way, trace included."""
    version = prompt_of(path) or "unversioned"
    for folder, pattern in ((OUT, f"{path.stem}.*"), (TRACES, f"{path.stem}.jsonl")):
        target = folder / "archive" / version
        for old in folder.glob(pattern):
            target.mkdir(parents=True, exist_ok=True)
            shutil.move(str(old), str(target / old.name))
    return version


todo = []
for c in args.cutoffs:
    if output(c).exists() and prompt_of(output(c)) == CURRENT:
        continue
    if output(c).exists():
        print(f"t={c}: earlier prompt {retire(output(c))} -> archived, running again", flush=True)
    todo.append(c)
say(f"stay {args.stay}: {len(todo)} of {len(args.cutoffs)} windows to run, "
    f"model {os.environ.get('VLLM_MODEL', 'vllm default')}, "
    f"{args.parallel} at a time")
running = {}
while todo or running:
    for cutoff, (proc, started) in list(running.items()):
        if proc.poll() is None:
            continue
        del running[cutoff]
        out = output(cutoff)
        if out.exists():
            subprocess.run([str(AGENT_PY), str(PORT / "tools/render_status_run.py"), str(out)],
                           capture_output=True, cwd=PORT, env=env)
            # Tool use of every current-prompt run of this stay so far, as one picture
            # (2026-09-29): tool_use_<stay>_arm<A|B>.png and .csv beside the runs.
            subprocess.run([sys.executable, str(PORT / "tools/plot_tool_use.py"), str(args.stay),
                            "--arm", args.arm],
                           capture_output=True, cwd=PORT)
            status = json.loads(out.read_text()).get("status") or {}
            say(f"t={cutoff}{SUFFIX}: done in {(time.time() - started) / 60:.1f} min -> "
                f"{((status.get('student') or {}).get('patient_status') or {}).get('label')}")
        else:
            say(f"t={cutoff}{SUFFIX}: exit {proc.returncode}, no output (see {window_log(cutoff).name})")
    while todo and len(running) < args.parallel:
        cutoff = todo.pop(0)
        log = open(window_log(cutoff), "w")
        cmd = [str(AGENT_PY), "src/runs/run_mimic.py", str(args.stay), "--cutoff", str(cutoff),
               "--max-steps", str(args.max_steps), "--max-tool-calls", str(args.max_tool_calls), "--arm", args.arm]
        running[cutoff] = (subprocess.Popen(cmd, cwd=PORT, env=env, stdout=log, stderr=subprocess.STDOUT),
                           time.time())
        say(f"t={cutoff}{SUFFIX}: started")
        time.sleep(10)
    time.sleep(20)
say("finished")
