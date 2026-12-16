#!/usr/bin/env python
"""Second Oracle model over the frozen prompts, through Vertex AI batch inference.

Thesis 3.2 checks how much the reference labels depend on the model: a second model labels the
same windows with the same prompt. Decided 2026-12-09: Gemini 4 Hydrogen, through batch (Gemini 4 has no flex
tier, and batch costs the same half price; the prompts lie in a bucket of the project only
for the run and are deleted right after it). The windows are the Oracle retest's: the 20 retest test
patients x 3 agent windows, the same half hours as the physician set oracle_validation_v6_test_retest.

Nothing of the frozen Oracle changes. The prompts are built by runner.annotate exactly as for the
Oracle (backend "handoff": prompt out, result.json in) and must hash equal to the prompts the Oracle's
retest sent, or `prepare` stops. Each request carries the generationConfig the Oracle's vertex backend
sends (JSON schema, thinkingLevel HIGH with thoughts, seed 42); only the model and the tier differ.
Validation, evidence resolution and targets are bin/annotate.py's, on the returned result.json.

Test labels stay sealed: this script prints statuses, error kinds and token counts, never a label.

    python bin/second_model_batch.py prepare --source runs/official_v2_test_agent_retest \
        --rundir runs/second_model_hydrogen_test_retest
    python bin/second_model_batch.py submit  --rundir runs/second_model_hydrogen_test_retest
    python bin/second_model_batch.py status  --rundir runs/second_model_hydrogen_test_retest
    python bin/second_model_batch.py collect --rundir runs/second_model_hydrogen_test_retest
    python bin/second_model_batch.py cleanup --rundir runs/second_model_hydrogen_test_retest

`submit` again after `collect` resends only the requests whose answer did not validate (the failed
answer is kept as result_try<N>.json). Data handling: the project's cacheConfig must say
disableCache=true (checked and saved before every submit); the bucket has soft delete off, so
`cleanup` removes the prompts and answers from Cloud Storage for good.
"""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

GOLD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GOLD / "src"))

from icu_gold.contract import SCHEMA, write_json  # noqa: E402
from icu_gold.runner import (_gcloud_value, _vertex_request, vertex_cache_config,  # noqa: E402
                             vertex_project)

MODEL = "gemini-4-hydrogen"
EFFORT = "high"            # thinkingLevel, as the Oracle (runner.VERTEX_EFFORT)
LOCATION = "global"
BUCKET_LOCATION = "us-central1"
#: Gemini 4 Hydrogen, global endpoint, batch tier (Model Garden pricing page, read 2026-12-09)
USD_PER_M = {"input": 0.75, "output": 3.75}
GCLOUD = shutil.which("gcloud") or str(Path.home() / "google-cloud-sdk/bin/gcloud")


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def gcloud(*args, check=True):
    out = subprocess.run([GCLOUD, *args], capture_output=True, text=True, timeout=600)
    if check and out.returncode != 0:
        sys.exit(f"gcloud {' '.join(args[:3])} failed: {out.stderr.strip()[-600:]}")
    return out


def aliases(rundir):
    return [p["alias"] for p in json.loads((rundir / "manifest.json").read_text())["patients"]]


def job_dirs(rundir, alias):
    return sorted(p for p in (rundir / alias / "job").glob("*") if (p / "prompt.txt").exists())


def annotate_handoff(rundir):
    """bin/annotate.py on the handoff backend: writes the prompts, or validates result.json.
    Its stdout carries label counts, so it is kept in a log file and only statuses are shown."""
    out = subprocess.run([sys.executable, str(GOLD / "bin" / "annotate.py"), "--rundir", str(rundir),
                          "--backend", "handoff", "--model", MODEL],
                         capture_output=True, text=True, cwd=GOLD)
    (rundir / "annotate_handoff.log").write_text(out.stdout + out.stderr)
    status = {}
    for alias in aliases(rundir):
        run = rundir / alias / "annotation_run.json"
        record = json.loads(run.read_text()) if run.exists() else {}
        status[alias] = (record.get("status"), record.get("errors") or [])
    return status


def bucket(project):
    return f"gs://{project}-oracle-batch"


def ensure_bucket(project):
    name = bucket(project)
    if gcloud("storage", "buckets", "describe", name, "--format=value(name)", check=False).returncode != 0:
        gcloud("storage", "buckets", "create", name, f"--project={project}", f"--location={BUCKET_LOCATION}",
               "--uniform-bucket-level-access", "--public-access-prevention", "--soft-delete-duration=0")
        print(f"bucket {name} created ({BUCKET_LOCATION}, soft delete off, no public access)")
    policy = json.loads(gcloud("storage", "buckets", "describe", name,
                               "--format=json(soft_delete_policy,public_access_prevention)").stdout)
    if int((policy.get("soft_delete_policy") or {}).get("retentionDurationSeconds") or 0) != 0:
        sys.exit(f"{name}: soft delete is on, deleted prompts would stay recoverable - turn it off first")
    if policy.get("public_access_prevention") != "enforced":
        sys.exit(f"{name}: public access prevention is not enforced")
    return name


def jobs_file(rundir):
    return rundir / "batch_jobs.json"


def load_jobs(rundir):
    path = jobs_file(rundir)
    return json.loads(path.read_text()) if path.exists() else []


# --- prepare ---------------------------------------------------------------------------------------

def prepare(args):
    source, rundir = Path(args.source).resolve(), Path(args.rundir).resolve()
    manifest = json.loads((source / "manifest.json").read_text())
    if args.only:
        keep = set(args.only.split(","))
        manifest["patients"] = [p for p in manifest["patients"] if p["alias"] in keep]
        if len(manifest["patients"]) != len(keep):
            sys.exit(f"--only: not all of {sorted(keep)} are in {source.name}")
    if rundir.exists() and any(rundir.iterdir()):
        sys.exit(f"{rundir} exists; prepare starts from an empty folder")
    rundir.mkdir(parents=True, exist_ok=True)
    manifest["second_model"] = {
        "source_run": str(source.relative_to(GOLD)), "model": MODEL, "reasoning_effort": EFFORT,
        "location": LOCATION, "tier": "batch", "seed": 42, "prepared_utc": now(),
        "decided_by": args.note or ("the author, 2026-12-09: Gemini 4 Hydrogen via batch (no flex for Gemini 4), prompts "
                                    "in a project bucket only for the run; same 20 patients and windows as the Oracle "
                                    "retest and the physician set")}
    write_json(rundir / "manifest.json", manifest)
    for patient in manifest["patients"]:
        (rundir / patient["alias"]).mkdir()
        shutil.copy2(source / patient["alias"] / "payload.json", rundir / patient["alias"] / "payload.json")
    annotate_handoff(rundir)
    # The prompt of every request must be byte-identical to the one the source run sent.
    mismatches, checked = [], 0
    for alias in aliases(rundir):
        sent = {json.loads(t.read_text()).get("prompt_sha256")
                for t in (source / alias / "job").glob("*/transport.json")}
        sent.discard(None)
        for job in job_dirs(rundir, alias):
            checked += 1
            if sha((job / "prompt.txt").read_text(encoding="utf-8")) not in sent:
                mismatches.append(f"{alias}/{job.name}")
    if mismatches or not checked:
        sys.exit(f"prompts differ from {source.name}: {mismatches or 'none built'}")
    print(f"{len(aliases(rundir))} patients, {checked} requests, every prompt identical to {source.name}")


# --- submit ----------------------------------------------------------------------------------------

def request_line(prompt):
    """The body runner.run_vertex sends for a Gemini model, without the tier headers."""
    return {"request": {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {
            "responseMimeType": "application/json",
            "responseJsonSchema": SCHEMA,
            "thinkingConfig": {"thinkingLevel": EFFORT.upper(), "includeThoughts": True},
            "seed": 42,
        }}}


def submit(args):
    rundir = Path(args.rundir).resolve()
    project = vertex_project()
    cache = vertex_cache_config(project)
    if not cache.get("disableCache"):
        sys.exit("data caching is on for this project; refusing to send MIMIC prompts")
    write_json(rundir / "vertex_cache_config.json", {"checked_utc": now(), "project": project, **cache})
    pending = [j for j in load_jobs(rundir) if j.get("state") not in ("collected", "abandoned")]
    if pending:
        sys.exit(f"job {pending[-1]['name']} not collected yet: run status/collect first")
    lines, keys, chars = [], [], 0
    for alias in aliases(rundir):
        run = rundir / alias / "annotation_run.json"
        if run.exists() and json.loads(run.read_text()).get("status") == "valid":
            continue
        for job in job_dirs(rundir, alias):
            result = job / "result.json"
            if result.exists():   # answered but invalid: keep it, ask again
                n = len(list(job.glob("result_try*.json"))) + 1
                result.rename(job / f"result_try{n}.json")
                for extra in ("reasoning.txt", "batch_transport.json"):
                    if (job / extra).exists():
                        (job / extra).rename(job / f"{Path(extra).stem}_try{n}{Path(extra).suffix}")
            prompt = (job / "prompt.txt").read_text(encoding="utf-8")
            lines.append(json.dumps(request_line(prompt), ensure_ascii=False))
            keys.append({"alias": alias, "job": job.name, "prompt_sha256": sha(prompt)})
            chars += len(prompt)
    if not lines:
        print("nothing to send: every patient is valid")
        return
    estimate = chars / 1.6 / 1e6 * USD_PER_M["input"] + len(lines) * 45000 / 1e6 * USD_PER_M["output"]
    print(f"{len(lines)} requests, {chars:,} prompt characters, estimate <= ${estimate:.2f} (batch list price)")
    if estimate > args.max_usd:
        sys.exit(f"estimate above --max-usd {args.max_usd}")
    if args.dry_run:
        return
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    local = rundir / f"batch_input_{stamp}.jsonl"
    local.write_text("\n".join(lines) + "\n", encoding="utf-8")
    prefix = f"{ensure_bucket(project)}/{rundir.name}/{stamp}"
    gcloud("storage", "cp", str(local), f"{prefix}/input.jsonl")
    local.unlink()   # the prompts stay in job/*/prompt.txt; no second local copy
    body = {"displayName": f"oracle2-{rundir.name}-{stamp}"[:120],
            "model": f"publishers/google/models/{MODEL}",
            "inputConfig": {"instancesFormat": "jsonl", "gcsSource": {"uris": [f"{prefix}/input.jsonl"]}},
            "outputConfig": {"predictionsFormat": "jsonl",
                             "gcsDestination": {"outputUriPrefix": f"{prefix}/output"}}}
    url = (f"https://aiplatform.googleapis.com/v1/projects/{project}/locations/{LOCATION}"
           "/batchPredictionJobs")
    reply = _vertex_request(url, project, body=body, method="POST")
    jobs = load_jobs(rundir)
    jobs.append({"name": reply["name"], "created_utc": now(), "prefix": prefix, "requests": keys,
                 "state": reply.get("state"), "model": MODEL})
    write_json(jobs_file(rundir), jobs)
    print(f"submitted {reply['name']} ({reply.get('state')})")


# --- status / collect --------------------------------------------------------------------------

def job_state(project, name):
    return _vertex_request(f"https://aiplatform.googleapis.com/v1/{name}", project)


def status(args):
    rundir = Path(args.rundir).resolve()
    project = vertex_project()
    jobs = load_jobs(rundir)
    for job in jobs:
        if job.get("state") in ("collected", "abandoned"):
            print(job["name"].split("/")[-1], job["state"])
            continue
        info = job_state(project, job["name"])
        job["state"] = info.get("state")
        print(job["name"].split("/")[-1], info.get("state"), json.dumps(info.get("completionStats") or {}),
              (info.get("error") or {}).get("message", ""))
    write_json(jobs_file(rundir), jobs)


def split_parts(response):
    answer, thought, finish = [], [], None
    for candidate in response.get("candidates") or []:
        finish = candidate.get("finishReason") or finish
        for part in (candidate.get("content") or {}).get("parts") or []:
            (thought if part.get("thought") else answer).append(part.get("text") or "")
    return "".join(answer) or None, "".join(thought) or None, finish


def collect(args):
    rundir = Path(args.rundir).resolve()
    project = vertex_project()
    jobs = load_jobs(rundir)
    open_jobs = [j for j in jobs if j.get("state") not in ("collected", "abandoned")]
    if not open_jobs:
        sys.exit("no job to collect")
    job = open_jobs[-1]
    info = job_state(project, job["name"])
    state = info.get("state")
    if state not in ("JOB_STATE_SUCCEEDED", "JOB_STATE_PARTIALLY_SUCCEEDED", "JOB_STATE_FAILED",
                     "JOB_STATE_CANCELLED", "JOB_STATE_EXPIRED"):
        sys.exit(f"{job['name'].split('/')[-1]} is {state}; wait")
    outdir = (info.get("outputInfo") or {}).get("gcsOutputDirectory") or f"{job['prefix']}/output"
    listing = gcloud("storage", "ls", "-r", outdir, check=False).stdout.split()
    files = [f for f in listing if f.endswith(".jsonl")]
    by_prompt = {r["prompt_sha256"]: r for r in job["requests"]}
    seen, failed_rows = set(), []
    for uri in files:
        text = gcloud("storage", "cat", uri).stdout
        for line in text.splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            prompt = row["request"]["contents"][0]["parts"][0]["text"]
            target = by_prompt.get(sha(prompt))
            if target is None:
                continue
            seen.add(target["prompt_sha256"])
            workdir = rundir / target["alias"] / "job" / target["job"]
            response = row.get("response") or {}
            answer, thought, finish = split_parts(response)
            usage = response.get("usageMetadata") or {}
            thoughts = usage.get("thoughtsTokenCount") or 0
            write_json(workdir / "batch_transport.json", {
                "backend": "vertex-batch", "batch_job": job["name"], "location": LOCATION,
                "model_requested": MODEL, "model_served": response.get("modelVersion"),
                "reasoning_effort": EFFORT, "service_tier_requested": "batch", "seed": 42,
                "status": row.get("status") or "", "processed_time": row.get("processed_time"),
                "finish_reason": finish,
                "usage": {"input_tokens": usage.get("promptTokenCount"),
                          "output_tokens": (usage.get("candidatesTokenCount") or 0) + thoughts,
                          "reasoning_tokens": thoughts,
                          "cached_input_tokens": usage.get("cachedContentTokenCount")},
                "traffic_type": usage.get("trafficType"),
                "reasoning_characters": len(thought or "")})
            if thought:
                (workdir / "reasoning.txt").write_text(thought, encoding="utf-8")
            if answer:
                (workdir / "result.json").write_text(answer, encoding="utf-8")
            else:
                failed_rows.append(f"{target['alias']}: {(row.get('status') or 'no answer')[:200]}")
    missing = [r["alias"] for r in job["requests"] if r["prompt_sha256"] not in seen]
    job["state"] = "collected"
    job["collected_utc"], job["job_state"] = now(), state
    job["missing"], job["failed_rows"] = missing, failed_rows
    write_json(jobs_file(rundir), jobs)
    result = annotate_handoff(rundir)
    valid = [a for a, (s, _) in result.items() if s == "valid"]
    print(f"{job['name'].split('/')[-1]} {state}: {len(seen)} answers, missing {missing}, "
          f"row errors {failed_rows}")
    print(f"valid {len(valid)} of {len(result)}")
    for alias, (s, errors) in result.items():
        if s != "valid":
            kinds = sorted({e.split(": ", 1)[-1].split(": ", 1)[-1][:60] for e in errors})
            print(f"  {alias} {s}: {kinds}")
    usage = [json.loads(p.read_text())["usage"] for p in rundir.glob("*/job/*/batch_transport.json")]
    tin = sum(u.get("input_tokens") or 0 for u in usage)
    tout = sum(u.get("output_tokens") or 0 for u in usage)
    cached = sum(u.get("cached_input_tokens") or 0 for u in usage)
    print(f"tokens (current answers): input {tin:,}, output {tout:,}, cached {cached:,}; "
          f"${tin / 1e6 * USD_PER_M['input'] + tout / 1e6 * USD_PER_M['output']:.2f} at batch list price")


# --- cleanup ---------------------------------------------------------------------------------------

def cleanup(args):
    rundir = Path(args.rundir).resolve()
    project = vertex_project()
    target = f"{bucket(project)}/{rundir.name}"
    out = gcloud("storage", "rm", "-r", target, check=False)
    left = gcloud("storage", "ls", "-r", target, check=False)
    gone = left.returncode != 0 or not left.stdout.strip()
    print(f"{target}: {'deleted' if gone else 'STILL THERE'}{'' if out.returncode == 0 else ' (rm: ' + out.stderr.strip()[-200:] + ')'}")
    jobs = load_jobs(rundir)
    for job in jobs:
        job["gcs_deleted_utc"] = now() if gone else None
    write_json(jobs_file(rundir), jobs)
    if not gone:
        sys.exit(1)


parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
sub = parser.add_subparsers(dest="command", required=True)
p = sub.add_parser("prepare")
p.add_argument("--source", required=True)
p.add_argument("--rundir", required=True)
p.add_argument("--only", default=None, help="comma-separated aliases of the source run (dry run)")
p.add_argument("--note", default=None, help="who decided the run and why, into the manifest (default: the retest run)")
p.set_defaults(func=prepare)
p = sub.add_parser("submit")
p.add_argument("--rundir", required=True)
p.add_argument("--max-usd", type=float, default=15.0)
p.add_argument("--dry-run", action="store_true", help="count and estimate, send nothing")
p.set_defaults(func=submit)
for name, func in (("status", status), ("collect", collect), ("cleanup", cleanup)):
    p = sub.add_parser(name)
    p.add_argument("--rundir", required=True)
    p.set_defaults(func=func)

if __name__ == "__main__":
    args = parser.parse_args()
    args.func(args)
