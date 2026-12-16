"""Backend-neutral Oracle runner.

The labelling protocol lives in ``contract.py``.  This module only moves a
prompt to a model and a JSON answer back, so that changing the teacher does not
change the contract.  The official labels come from ``vertex``. Other code can add its own backends
and call this module as a library.

``openai``
    The metered key already configured for the MIRA arm in
    ``agent/src/.env``, on ``gpt-5.6-luna``.  Requested on the flex
    tier, which is about half the price and queues; ``llm_compat`` in that port
    records that flex 429s under load and stalls high-effort requests, so the
    tier that actually served each call is recorded per request rather than
    assumed, and a 429 falls back to the standard tier.

``handoff``
    Writes the prompt and waits for ``result.json`` to be supplied by any other
    model.  Used to run a second teacher over byte-identical inputs, which is
    the only way to tell a contract problem from a model problem.

``vertex``
    Google's Agent Platform (Vertex AI) through the native ``generateContent``
    endpoint - the OpenAI-compatible one rejects flex ("Flex API is not
    supported with chatCompletions API") - authenticated with Application
    Default Credentials from the gcloud CLI.
    Requested on the flex tier and retried on that tier: unlike ``openai`` it
    never falls back to standard, because a silent fallback doubles the price.
    A serverless open model (``deepseek-ai/deepseek-v4.1-flash-maas``) goes to the
    OpenAI-compatible endpoint instead, on the standard tier, the only one it has.
    Either way the model's reasoning text, where it returns one, is kept as
    ``reasoning.txt`` beside ``result.json``.
    ``bin/annotate.py`` refuses it while the project's data caching is on and
    saves the check in the run folder; ``bin/vertex_smoke.py`` tests it on a
    synthetic patient.

Either way :func:`contract.validate_result` is the gate, and a failure is
recorded as a failure.  Nothing is ever backfilled with a default label.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import shutil
import subprocess
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

from .contract import (PROMPT_PROVENANCE, SCHEMA, digest, format_prompt, provenance_for, resolve_evidence,
                       validate_result, write_json)

def job_key(prompt, model, *, backend=None, reasoning_effort=None, service_tier=None):
    """Separate jobs by input, schema, model and requested execution settings."""
    return hashlib.sha256("\0".join([
        hashlib.sha256(prompt.encode()).hexdigest(), digest(SCHEMA), model or "",
        backend or "", reasoning_effort or "", service_tier or "",
    ]).encode()).hexdigest()[:16]


#: The MIRA arm's model, so teacher and agent are the same family unless a run
#: manifest says otherwise. RealICU used a pro-tier model for its own Oracle,
#: which is a reason to treat this as a pilot teacher and not a fixed choice.
OPENAI_MODEL = "gpt-5.6-luna"
#: Flex will not schedule high-effort reasoning (measured at 842 s and 931 s in
#: this workspace, and the source of every stall seen). Medium is the effort
#: that fits the requested tier; it is recorded, not hidden.
OPENAI_EFFORT = "medium"


def run_openai(prompt, workdir: Path, model=None, service_tier="flex",
               effort=OPENAI_EFFORT, timeout=3600):
    from dotenv import load_dotenv
    from openai import OpenAI

    load_dotenv(Path(__file__).resolve().parents[3] / "agent/src/.env",
                override=False)
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY not set; expected it in "
                           "agent/src/.env")
    workdir.mkdir(parents=True, exist_ok=True)
    client = OpenAI(timeout=timeout, max_retries=2)
    body = {
        "model": model or OPENAI_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "response_format": {"type": "json_schema", "json_schema": {
            "name": "icu_gold_annotation", "schema": SCHEMA, "strict": True}},
        "reasoning_effort": effort,
        "seed": 42,
    }
    attempts, started, response = [], time.time(), None
    for tier in ([service_tier, None] if service_tier else [None]):
        kwargs = dict(body, **({"service_tier": tier} if tier else {}))
        try:
            response = client.chat.completions.create(**kwargs)
            attempts.append({"tier_requested": tier, "outcome": "ok"})
            break
        except Exception as exc:  # noqa: BLE001 - the tier fallback needs them all
            attempts.append({"tier_requested": tier,
                             "outcome": type(exc).__name__, "detail": str(exc)[:500]})
            if tier is None:
                break
    usage = getattr(response, "usage", None) if response else None
    transport = {
        "backend": "openai", "model_requested": body["model"],
        "model_served": getattr(response, "model", None) if response else None,
        "reasoning_effort": effort, "service_tier_requested": service_tier,
        "service_tier_used": getattr(response, "service_tier", None) if response else None,
        "seed": body["seed"], "attempts": attempts,
        "seconds": round(time.time() - started, 1),
        "usage": None if usage is None else {
            "input_tokens": usage.prompt_tokens, "output_tokens": usage.completion_tokens,
            "reasoning_tokens": getattr(
                getattr(usage, "completion_tokens_details", None), "reasoning_tokens", None),
            "cached_input_tokens": getattr(
                getattr(usage, "prompt_tokens_details", None), "cached_tokens", None),
        },
    }
    if response is None:
        return None, transport
    choice = response.choices[0]
    transport["finish_reason"] = choice.finish_reason
    raw = choice.message.content
    if raw:
        (workdir / "result.json").write_text(raw)
    return raw, transport


#: Agent Platform's Gemini 3.8 Flash: the model the trial credit pays for at a
#: price the Oracle sample fits in (introductory until 2026-12-31).
VERTEX_MODEL = "gemini-3.8-flash"
#: Sent as ``thinkingLevel``. 3.8 Flash accepts LOW, MEDIUM (its default) and
#: HIGH; MINIMAL is a validation error, and temperature/top_p/top_k are ignored.
VERTEX_EFFORT = "high"
#: Flex PayGo is served on the global endpoint only.
VERTEX_LOCATION = "global"
#: Flex PayGo is half the standard price, queues longer and is throttled more.
#: ``shared`` keeps a request off provisioned throughput, of which there is none.
VERTEX_TIER_HEADERS = {
    "flex": {"X-Vertex-AI-LLM-Shared-Request-Type": "flex",
             "X-Vertex-AI-LLM-Request-Type": "shared"},
    "standard": {},
}
VERTEX_RETRYABLE = {408, 429, 500, 502, 503, 504}


def _gcloud_value(*args) -> str:
    gcloud = shutil.which("gcloud") or str(Path.home() / "google-cloud-sdk/bin/gcloud")
    try:
        out = subprocess.run([gcloud, *args], capture_output=True, text=True, timeout=120)
    except FileNotFoundError:
        raise RuntimeError("gcloud not found; install the Google Cloud CLI") from None
    if out.returncode != 0:
        raise RuntimeError(f"gcloud {' '.join(args)} failed: {out.stderr.strip()[-400:]}")
    return out.stdout.strip()


def vertex_project() -> str:
    project = (os.environ.get("VERTEX_PROJECT")
               or _gcloud_value("config", "get-value", "project"))
    if not project or project == "(unset)":
        raise RuntimeError("no Google Cloud project: set VERTEX_PROJECT or run "
                           "gcloud config set project PROJECT_ID")
    return project


def _vertex_request(url, project, body=None, method="GET", headers=None, timeout=60):
    """One authenticated call. The access token lives an hour, so it is fetched
    per call rather than once per run."""
    token = _gcloud_value("auth", "application-default", "print-access-token")
    request = urllib.request.Request(
        url, method=method,
        data=None if body is None else json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json",
                 # user credentials need a project to bill the quota against
                 "x-goog-user-project": project, **(headers or {})})
    with urllib.request.urlopen(request, timeout=timeout) as reply:
        return json.loads(reply.read() or b"{}")


class _StreamError(Exception):
    """An error object inside the event stream, after the 200 had been sent."""

    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


#: Seconds without a single byte before a streamed call counts as dead. Streaming is
#: what makes this possible: a non-streamed call is silent until the whole answer is
#: done, so a connection lost when the laptop changed network (2026-10-22) looked
#: exactly like a slow model and was only noticed at the 30-minute timeout.
VERTEX_IDLE_TIMEOUT = 600


def _vertex_stream(url, project, body, headers, idle_timeout=VERTEX_IDLE_TIMEOUT):
    """Server-sent events of one authenticated call, one parsed JSON object each."""
    token = _gcloud_value("auth", "application-default", "print-access-token")
    request = urllib.request.Request(
        url, method="POST", data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json",
                 "x-goog-user-project": project, **(headers or {})})
    with urllib.request.urlopen(request, timeout=idle_timeout) as reply:
        for raw in reply:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                return
            event = json.loads(data)
            if isinstance(event, list):
                event = event[0] if event else {}
            if "error" in event:
                error = event["error"] or {}
                raise _StreamError(error.get("code"), str(error.get("message"))[:500])
            yield event


def vertex_cache_config(project=None, disable=False) -> dict:
    """Gemini prompts are cached for up to 24 h unless this is switched off,
    and zero data retention requires it off. One switch for the whole
    project, in every region."""
    project = project or vertex_project()
    url = f"https://us-central1-aiplatform.googleapis.com/v1/projects/{project}/cacheConfig"
    if disable:
        _vertex_request(url, project, method="PATCH", body={
            "name": f"projects/{project}/cacheConfig", "disableCache": True})
    return _vertex_request(url, project)


def _vertex_open_model(model) -> bool:
    """A serverless open model ("deepseek-ai/deepseek-v4.1-flash-maas") rather than Gemini:
    served only through the OpenAI-compatible endpoint, which has no flex tier."""
    return "/" in model


def run_vertex(prompt, workdir: Path, model=None, service_tier=None,
               effort=VERTEX_EFFORT, timeout=1800, attempts=6):
    model = model or VERTEX_MODEL
    open_model = _vertex_open_model(model)
    service_tier = service_tier or ("standard" if open_model else "flex")
    if service_tier not in VERTEX_TIER_HEADERS:
        raise ValueError(f"vertex tier must be one of {sorted(VERTEX_TIER_HEADERS)}")
    if open_model and service_tier != "standard":
        raise ValueError("flex exists only for Gemini on Vertex")
    workdir.mkdir(parents=True, exist_ok=True)
    started, log, response, fatal = time.time(), [], None, False
    try:
        project = vertex_project()
    except RuntimeError as exc:
        return None, {"backend": "vertex", "fatal_error": True,
                      "attempts": [{"attempt": 0, "outcome": "RuntimeError",
                                    "detail": str(exc)[:500]}]}
    host = ("aiplatform.googleapis.com" if VERTEX_LOCATION == "global"
            else f"{VERTEX_LOCATION}-aiplatform.googleapis.com")
    base = f"https://{host}/v1/projects/{project}/locations/{VERTEX_LOCATION}"
    if open_model:
        url = f"{base}/endpoints/openapi/chat/completions"
        # Without reasoning_effort DeepSeek V4.1 Flash answers without thinking at all
        # (2026-10-22); the published benchmark numbers are for "max".
        body = {"model": model, "messages": [{"role": "user", "content": prompt}],
                "response_format": {"type": "json_schema", "json_schema": {
                    "name": "icu_gold_annotation", "schema": SCHEMA, "strict": True}},
                "reasoning_effort": effort, "max_tokens": 65536, "seed": 42,
                "stream": True, "stream_options": {"include_usage": True}}
    else:
        url = f"{base}/publishers/google/models/{model}:streamGenerateContent?alt=sse"
        body = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "responseMimeType": "application/json",
                "responseJsonSchema": SCHEMA,
                # includeThoughts returns a summary of the thinking, kept for review
                "thinkingConfig": {"thinkingLevel": effort.upper(), "includeThoughts": True},
                "seed": 42,
            },
        }
    # The server-side timeout caps at 30 minutes.
    headers = {**VERTEX_TIER_HEADERS[service_tier],
               "X-Server-Timeout": str(int(min(timeout, 1800)))}
    # Flex can hold a request in its queue without sending a byte: on 2026-11-02 one
    # chunk was cut six times at the 600 s idle mark while the server would have waited
    # 30 minutes. On flex the idle limit is the server's own timeout.
    idle = int(min(timeout, 1800)) if service_tier == "flex" else VERTEX_IDLE_TIMEOUT
    answer = thought = finish = served = tier_used = block = None
    usage = None
    for attempt in range(1, attempts + 1):
        answer, thought, finish, served, tier_used, block, u = [], [], None, None, None, None, {}
        try:
            for event in _vertex_stream(url, project, body, headers, idle_timeout=idle):
                if open_model:
                    served = event.get("model") or served
                    for choice in event.get("choices") or []:
                        delta = choice.get("delta") or {}
                        answer.append(delta.get("content") or "")
                        thought.append(delta.get("reasoning_content") or delta.get("reasoning") or "")
                        finish = choice.get("finish_reason") or finish
                    u = event.get("usage") or u
                else:
                    served = event.get("modelVersion") or served
                    u = event.get("usageMetadata") or u
                    if "promptFeedback" in event and not event.get("candidates"):
                        block = (event["promptFeedback"] or {}).get("blockReason") or block
                    for candidate in event.get("candidates") or []:
                        finish = candidate.get("finishReason") or finish
                        for part in (candidate.get("content") or {}).get("parts") or []:
                            (thought if part.get("thought") else answer).append(part.get("text", ""))
            if not open_model and finish is None and block is None:
                # Flex closed two streams mid-thought without an error (2026-11-02): no
                # finish reason, no answer, no token count. That is a lost call, not an
                # answer, so it is retried like a dropped connection.
                log.append({"attempt": attempt, "outcome": "stream ended without a finish reason",
                            "detail": f"{len(''.join(answer))} answer and "
                                      f"{len(''.join(thought))} thought characters"})
            else:
                log.append({"attempt": attempt, "outcome": "ok"})
                response = True
                break
        except urllib.error.HTTPError as exc:
            log.append({"attempt": attempt, "outcome": f"HTTP {exc.code}",
                        "detail": exc.read().decode(errors="replace")[:500]})
            if exc.code not in VERTEX_RETRYABLE:
                fatal = True
                break
        except _StreamError as exc:
            log.append({"attempt": attempt, "outcome": f"stream error {exc.code}",
                        "detail": str(exc)})
            if exc.code not in VERTEX_RETRYABLE:
                fatal = True
                break
        except RuntimeError as exc:  # gcloud or credentials, not the network
            log.append({"attempt": attempt, "outcome": "RuntimeError", "detail": str(exc)[:500]})
            fatal = True
            break
        except (urllib.error.URLError, OSError, http.client.HTTPException) as exc:
            # idle timeout, reset or truncated stream: the connection, not the request
            log.append({"attempt": attempt, "outcome": type(exc).__name__,
                        "detail": str(exc)[:500]})
        if attempt < attempts:
            time.sleep(min(600, 30 * 2 ** (attempt - 1)))
    raw = "".join(answer or []) or None if response else None
    reasoning = "".join(thought or []) or None if response else None
    if response and u:
        if open_model:
            tier_used = ((u.get("extra_properties") or {}).get("google") or {}).get("traffic_type")
            usage = {"input_tokens": u.get("prompt_tokens"), "output_tokens": u.get("completion_tokens"),
                     "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                     "cached_input_tokens": (u.get("prompt_tokens_details") or {}).get("cached_tokens")}
        else:
            thoughts = u.get("thoughtsTokenCount") or 0
            tier_used = u.get("trafficType")
            # Thinking tokens are billed as output, as OpenAI's reasoning tokens are.
            usage = {"input_tokens": u.get("promptTokenCount"),
                     "output_tokens": (u.get("candidatesTokenCount") or 0) + thoughts,
                     "reasoning_tokens": thoughts,
                     "cached_input_tokens": u.get("cachedContentTokenCount")}
    transport = {
        "backend": "vertex", "endpoint": url, "location": VERTEX_LOCATION,
        "model_requested": model, "model_served": served,
        "reasoning_effort": effort, "service_tier_requested": service_tier,
        # ON_DEMAND_FLEX when flex served the call; the header alone proves nothing
        "service_tier_used": tier_used,
        "request_headers": headers, "seed": 42,
        "attempts": log, "fatal_error": fatal, "seconds": round(time.time() - started, 1),
        "usage": usage, "finish_reason": finish,
        "reasoning_characters": len(reasoning) if reasoning else 0,
    }
    if block:
        transport["block_reason"] = block
    if reasoning:
        (workdir / "reasoning.txt").write_text(reasoning, encoding="utf-8")
    if raw:
        (workdir / "result.json").write_text(raw)
    return raw, transport


def run_handoff(prompt, workdir: Path, model=None):
    """Prompt out, ``result.json`` in. No network call from here."""
    workdir.mkdir(parents=True, exist_ok=True)
    write_json(workdir / "schema.json", SCHEMA)
    (workdir / "prompt.txt").write_text(prompt)
    result_path = workdir / "result.json"
    raw = result_path.read_text() if result_path.exists() else None
    return raw, {"backend": "handoff", "model_requested": model,
                 "awaiting": raw is None, "inbox": str(result_path)}


#: Windows per request. Under the v3 schema six came back clean; eleven produced
#: invented and duplicated citation ids and doubled the misbucketing rate;
#: fourteen returned the last two windows twice. The v4 window object carries
#: four domain judgements as well as the overall one and is about 2.5x the text,
#: and at six the model silently returned five windows with finish_reason=stop -
#: not truncation, just drift. Three is the size that leaves margin. Since the
#: requested windows now sit at the end of the prompt, the long record ahead of
#: them is a cached prefix, so a smaller chunk no longer costs a full re-read.
WINDOWS_PER_REQUEST = 3


def _call(backend, prompt, workdir, model, timeout, *, reasoning_effort=None,
          service_tier=None):
    options = {}
    if reasoning_effort is not None:
        options["effort"] = reasoning_effort
    if service_tier is not None:
        options["service_tier"] = service_tier
    if backend == "openai":
        return run_openai(prompt, workdir, model=model, timeout=timeout, **options)
    if backend == "vertex":
        return run_vertex(prompt, workdir, model=model, timeout=timeout, **options)
    if backend == "handoff":
        return run_handoff(prompt, workdir, model=model)
    raise ValueError(f"unknown backend {backend}")


def summarise(patient_dir: Path, backend="openai", model=None, cache_dir=None,
              timeout=1800):
    """One orientation brief per stay. A single request; no chunking needed."""
    from .contract import (SUMMARY_SCHEMA, SUMMARY_VERSION, format_summary_prompt,
                           validate_summary)

    payload = json.loads((patient_dir / "payload.json").read_text())
    prompt = format_summary_prompt(payload)
    key = job_key(prompt, model)
    workdir = Path(cache_dir or (patient_dir / "job_summary")) / key
    # The schema differs from the annotation schema, so the backends have to be
    # told; the backends read SCHEMA from the module, hence the swap.
    global SCHEMA
    annotation_schema, SCHEMA = SCHEMA, SUMMARY_SCHEMA
    try:
        raw, transport = _call(backend, prompt, workdir, model, timeout)
    finally:
        SCHEMA = annotation_schema
    record = {"alias": payload["patient_alias"], "summary_version": SUMMARY_VERSION,
              "prompt_characters": len(prompt),
              "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
              "schema_sha256": digest(SUMMARY_SCHEMA), "transport": transport}
    if raw is None:
        record.update(status="no_output", errors=["backend produced no output"])
        write_json(patient_dir / "stay_summary_run.json", record)
        return record
    try:
        result = json.loads(raw)
    except json.JSONDecodeError as exc:
        record.update(status="unparseable", errors=[f"invalid JSON: {exc}"])
        write_json(patient_dir / "stay_summary_run.json", record)
        return record
    errors = validate_summary(payload, result)
    record.update(status="valid" if not errors else "invalid", errors=errors)
    if not errors:
        write_json(patient_dir / "stay_summary.json", result)
    else:
        write_json(patient_dir / "stay_summary_rejected.json", result)
    write_json(patient_dir / "stay_summary_run.json", record)
    return record


def _reusable(workdir: Path, part):
    """The finished answer to this exact request, or None.

    The job key hashes the prompt, schema, model, backend and execution settings,
    so a job folder holding a transport that explicitly succeeded and a result that
    still validates is the answer to the identical request. Without this a rerun
    after an interrupted run re-sent every chunk already paid for. Only transports
    that record ``fatal_error: false`` qualify (the vertex backend's, and those of any
    other backend that records it), so nothing else changes behaviour.
    """
    transport_path, result_path = workdir / "transport.json", workdir / "result.json"
    if not (transport_path.exists() and result_path.exists()):
        return None
    transport = json.loads(transport_path.read_text())
    if transport.get("fatal_error") is not False:
        return None
    raw = result_path.read_text()
    try:
        if validate_result(part, json.loads(raw)):
            return None
    except json.JSONDecodeError:
        return None
    return raw, {**transport, "reused_from_cache": True}


def annotate(patient_dir: Path, backend="vertex", model=None, cache_dir=None,
             timeout=1800, windows_per_request=WINDOWS_PER_REQUEST,
             reasoning_effort=None, service_tier=None, reuse=True):
    if windows_per_request < 1:
        raise ValueError("windows_per_request must be positive")
    payload = json.loads((patient_dir / "payload.json").read_text())
    requested = payload["windows"]
    chunks = [requested[i:i + windows_per_request]
              for i in range(0, len(requested), max(1, windows_per_request))]
    transports, windows, errors = [], [], []
    #: Keys assigned in earlier chunks, carried into later ones. Without this a
    #: chunk boundary renames the problem - the first run turned
    #: ``intraperitoneal_bleeding`` into ``intraperitoneal_hemorrhage`` at chunk
    #: three - and a renamed key is a new episode, which is precisely what the
    #: key exists to prevent.
    established: dict[str, dict] = {}
    for number, chunk in enumerate(chunks, 1):
        part = dict(payload, windows=chunk)
        if established:
            part["established_problem_keys"] = [
                {"problem_key": key, **value} for key, value in established.items()]
        prompt = format_prompt(part)
        key = job_key(prompt, model, backend=backend,
                      reasoning_effort=reasoning_effort, service_tier=service_tier)
        workdir = Path(cache_dir or (patient_dir / "job")) / key
        workdir.mkdir(parents=True, exist_ok=True)
        # Preserve the actual chunk input, including established problem keys.
        # An extraction-time prompt.txt alone cannot reconstruct later chunks.
        (workdir / "prompt.txt").write_text(prompt, encoding="utf-8")
        write_json(workdir / "prompt_provenance.json", provenance_for(part))
        cached = _reusable(workdir, part) if reuse else None
        raw, transport = cached or _call(backend, prompt, workdir, model, timeout,
                                         reasoning_effort=reasoning_effort,
                                         service_tier=service_tier)
        transport.update(chunk=number, chunks=len(chunks),
                         window_ids=[w["window_id"] for w in chunk],
                         prompt_characters=len(prompt),
                         prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                         prompt_version=provenance_for(part)["prompt_version"])
        transports.append(transport)
        write_json(workdir / "transport.json", transport)
        if raw is None:
            errors.append(f"chunk {number}: backend produced no output")
            if transport.get("fatal_error"):
                break
            continue
        try:
            piece = json.loads(raw)
        except json.JSONDecodeError as exc:
            errors.append(f"chunk {number}: invalid JSON: {exc}")
            (patient_dir / f"annotation_raw_{number}.txt").write_text(raw)
            continue
        problems = validate_result(part, piece)
        if problems:
            errors.extend(f"chunk {number}: {message}" for message in problems)
            continue
        windows.extend(piece["windows"])
        for window in piece["windows"]:
            for problem in window["acute_problems"]:
                established.setdefault(problem["problem_key"], {
                    "problem_name": problem["problem_name"],
                    "domain": problem["domain"]})
    record = {"alias": payload["patient_alias"],
              "payload_version": payload.get("version"),
              "prompt_provenance": provenance_for(payload),
              "windows_requested": len(requested),
              "windows_per_request": windows_per_request,
              "backend": backend, "model_requested": model,
              "reasoning_effort": reasoning_effort, "service_tier_requested": service_tier,
              "chunks": len(chunks),
              "schema_sha256": digest(SCHEMA),
              "transport": transports[0] if len(transports) == 1 else transports,
              "transports": transports}
    if errors or len(windows) != len(requested):
        record.update(status="invalid",
                      errors=errors or ["chunk windows did not sum to the request"])
        write_json(patient_dir / "annotation_run.json", record)
        return record
    result = {"patient_alias": payload["patient_alias"], "windows": windows}
    errors = validate_result(payload, result)
    write_json(patient_dir / "annotation.json", result)
    if errors:
        record.update(status="invalid", errors=errors)
        write_json(patient_dir / "annotation_run.json", record)
        return record
    resolved, disagreements, repairs = resolve_evidence(payload, result)
    write_json(patient_dir / "annotation_resolved.json", resolved)
    labels = sum(1 + len(w["acute_problems"]) for w in result["windows"])
    citations = sum(len(l["available_evidence_ids"])
                    + len(l["hindsight_or_unknown_availability_ids"])
                    for w in result["windows"]
                    for l in [w["patient_status"], *w["acute_problems"]])
    usage = [t.get("usage") for t in transports if t.get("usage")]
    record["usage_total"] = {
        field: sum((u.get(field) or 0) for u in usage)
        for field in ("input_tokens", "output_tokens", "reasoning_tokens")
    } if usage else None
    record.update(status="valid", errors=[],
                  labels=labels, citations=citations,
                  provenance_disagreements=disagreements,
                  repairs=repairs,
                  provenance_disagreement_rate=(
                      round(len(disagreements) / citations, 4) if citations else None))
    write_json(patient_dir / "annotation_run.json", record)
    return record
