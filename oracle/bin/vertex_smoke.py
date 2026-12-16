#!/usr/bin/env python
"""Vertex plumbing test on a synthetic patient: one window, no patient data.

Checks what a real Oracle run on Vertex depends on, in order: Application
Default Credentials, the project, the project-wide data-caching switch that
zero data retention requires, and one Oracle request on the flex tier through
the same ``annotate`` path a real run takes - prompt, schema, validation and
evidence resolution included. The payload is the fixture from
``tests/test_pipeline.py``, so nothing here falls under the MIMIC data use
agreement.
"""

import argparse
import json
import sys
import urllib.error
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
sys.path.insert(0, str(HERE / "tests"))

from icu_gold.contract import write_json  # noqa: E402
from icu_gold.runner import (VERTEX_MODEL, annotate, vertex_cache_config,  # noqa: E402
                             vertex_project)
from test_pipeline import PAYLOAD  # noqa: E402

#: Gemini 3.8 Flash, flex tier, global endpoint, USD per 1M tokens; introductory
#: until 2026-12-31 (Agent Platform pricing page, read 2026-10-21). Standard is
#: twice this.
FLEX_USD_PER_M = {"input": 0.375, "output": 1.875}

parser = argparse.ArgumentParser()
parser.add_argument("--disable-cache", action="store_true",
                    help="switch the project's data caching off before the test")
parser.add_argument("--model", default=None, help=f"default {VERTEX_MODEL}")
parser.add_argument("--effort", default="high", choices=["minimal", "low", "medium", "high", "max"],
                    help="Gemini 3.8 Flash takes low/medium/high; DeepSeek also max")
parser.add_argument("--tier", default=None, choices=["flex", "standard"],
                    help="default: flex for Gemini, standard for open models")
parser.add_argument("--window", default="w00060",
                    help="the one synthetic window to label (w00030, w00060, w00300)")
args = parser.parse_args()

try:
    project = vertex_project()
    cache = vertex_cache_config(project, disable=args.disable_cache)
except RuntimeError as exc:  # gcloud missing, not logged in, or no project
    sys.exit(f"setup: {exc}")
except urllib.error.HTTPError as exc:  # e.g. 403 while the API is not enabled
    sys.exit(f"cacheConfig: HTTP {exc.code} {exc.read().decode(errors='replace')[:600]}")
print("project:    ", project)
print("cacheConfig:", json.dumps(cache))

stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
rundir = HERE / "runs" / f"vertex_smoke_{stamp}"
patient = rundir / PAYLOAD["patient_alias"]
patient.mkdir(parents=True)
windows = [w for w in PAYLOAD["windows"] if w["window_id"] == args.window]
if not windows:
    sys.exit(f"no synthetic window {args.window}")
write_json(patient / "payload.json", dict(PAYLOAD, windows=windows))
# Kept for the methods section: when the switch was checked, and what it said.
write_json(rundir / "cache_config.json", {"checked_utc": stamp, "project": project, **cache})

record = annotate(patient, backend="vertex", model=args.model,
                  reasoning_effort=args.effort, service_tier=args.tier, reuse=False)

transport = record["transports"][0]
usage = transport.get("usage") or {}
tier = transport.get("service_tier_requested")
price = 1 if tier == "flex" else 2
cost = price * ((usage.get("input_tokens") or 0) * FLEX_USD_PER_M["input"]
                + (usage.get("output_tokens") or 0) * FLEX_USD_PER_M["output"]) / 1e6
print("status:     ", record["status"], json.dumps(record["errors"])[:600])
print("model:      ", transport.get("model_served"), "| tier requested:", tier,
      "| served as:", transport.get("service_tier_used"),
      "| reasoning chars:", transport.get("reasoning_characters"))
print("attempts:   ", json.dumps(transport.get("attempts"))[:600])
print("seconds:    ", transport.get("seconds"))
print("tokens:     ", json.dumps(usage))
if "/" not in (transport.get("model_requested") or ""):  # the rates above are Gemini's
    print(f"cost:        ~${cost:.4f}")
print("files:      ", rundir)
if not cache.get("disableCache"):
    print("NOTE: data caching is ON for this project - not zero data retention. "
          "Rerun with --disable-cache.")
sys.exit(0 if record["status"] == "valid" else 1)
