#!/usr/bin/env python
"""Run the Oracle pass over built payloads and derive the trigger targets."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from icu_gold import targets  # noqa: E402
from icu_gold.contract import write_json  # noqa: E402
from icu_gold.runner import WINDOWS_PER_REQUEST, annotate  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--rundir", default="runs/smoke3")
parser.add_argument("--backend", default="vertex",
                    choices=["vertex", "openai", "handoff"])
parser.add_argument("--model", default=None)
parser.add_argument("--reasoning-effort", choices=["low", "medium", "high", "xhigh", "max"],
                    default=None)
parser.add_argument("--service-tier", default=None,
                    help="Explicit requested tier; omit for the backend default (vertex: flex).")
parser.add_argument("--timeout", type=float, default=1800,
                    help="Timeout in seconds per model request")
parser.add_argument("--only", default=None, help="restrict to one alias")
parser.add_argument("--windows-per-request", type=int, default=WINDOWS_PER_REQUEST,
                    help="Windows per model call. The default is the size the "
                         "runner records as reliable for the current schema; a "
                         "hard-coded default here silently overrode it once.")
parser.add_argument("--fresh", action="store_true",
                    help="re-send every request even when an identical one already "
                         "succeeded (test-retest). By default a rerun reuses finished "
                         "chunks, so stopping at a usage limit costs nothing twice.")
parser.add_argument("--targets-only", action="store_true",
                    help="skip the model call; re-derive targets from annotation.json")
args = parser.parse_args()

# Vertex caches Gemini prompts for up to 24 h unless the project switches it off,
# so a run refuses to start while it is on, and the check is saved with the run
# for the methods section. Abuse monitoring stays as Google's online terms set it
# (decided 2026-10-21).
cache_check = None
if args.backend == "vertex" and not args.targets_only:
    from datetime import datetime, timezone
    from icu_gold.runner import vertex_cache_config, vertex_project  # noqa: E402
    try:
        project = vertex_project()
        cache = vertex_cache_config(project)
    except RuntimeError as exc:  # gcloud missing, not logged in, or no project
        sys.exit(f"vertex: {exc}")
    if not cache.get("disableCache"):
        sys.exit("vertex: data caching is still on for this project, so it is not zero "
                 "data retention. Run bin/vertex_smoke.py --disable-cache first.")
    cache_check = {"checked_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   "project": project, **cache}

rundir = Path(args.rundir).resolve()
manifest = json.loads((rundir / "manifest.json").read_text())
if cache_check:
    write_json(rundir / "vertex_cache_config.json", cache_check)
aliases = [p["alias"] for p in manifest["patients"]]
if args.only:
    aliases = [a for a in aliases if a == args.only] or sys.exit(f"no such alias {args.only}")

summary = []
for alias in aliases:
    folder = rundir / alias
    if not args.targets_only:
        record = annotate(folder, backend=args.backend, model=args.model,
                          reasoning_effort=args.reasoning_effort,
                          service_tier=args.service_tier, timeout=args.timeout,
                          windows_per_request=args.windows_per_request,
                          reuse=not args.fresh)
        print(alias, record["status"], json.dumps(record["errors"])[:400])
        if record["status"] != "valid":
            summary.append({"alias": alias, "status": record["status"]})
            if any(t.get("fatal_error") for t in record.get("transports", [])):
                print("Stopping batch after a backend/configuration failure.")
                break
            continue
    elif not (folder / "annotation.json").exists():
        print(alias, "no annotation.json")
        continue
    payload = json.loads((folder / "payload.json").read_text())
    # Targets are derived from the RESOLVED annotation: availability is
    # recomputed from the stored times, never taken from the model's own
    # bucketing. See contract.resolve_evidence.
    resolved_path = folder / "annotation_resolved.json"
    if not resolved_path.exists():
        from icu_gold.contract import resolve_evidence
        raw = json.loads((folder / "annotation.json").read_text())
        resolved, disagreements, _ = resolve_evidence(payload, raw)
        write_json(resolved_path, resolved)
        print(f"  resolved {len(disagreements)} provenance disagreement(s)")
    annotation = json.loads(resolved_path.read_text())
    # The review subsample is two-hourly, so consecutive annotated windows are
    # 90 minutes apart and every transition masks as after_gap. Trigger targets
    # can only come from a dense run (--annotate-windows all); deriving them
    # here would emit a page of structural zeros that look like findings.
    if manifest.get("annotate_windows") == "review":
        print(f"  {alias}: review subsample ({len(annotation['windows'])} windows, "
              f"{manifest.get('review_stride_hours')}h apart) - "
              f"targets not derived, build a dense run for those")
        summary.append({"alias": alias, "status": "valid",
                        "purpose": "physician_review_only"})
        continue
    rows = targets.derive(payload, annotation)
    stats = targets.summarise(rows)
    write_json(folder / "targets.json", {"rows": rows, "summary": stats})
    run = json.loads((folder / "annotation_run.json").read_text())
    summary.append({"alias": alias, "status": "valid",
                    "provenance_disagreements": len(run.get("provenance_disagreements", [])),
                    "citations": run.get("citations"), **stats})
    print("  targets:", json.dumps(stats))

write_json(rundir / "summary.json", summary)
if any(row["status"] != "valid" for row in summary):
    sys.exit(1)
