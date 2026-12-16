"""Read the blinded student's runs so the review console can show them.

`oracle` produces the teacher's labels with the whole stay in view.
`agent`'s status arm answers the same question from the record as it
stood at the window edge, through tools that enforce that edge. The two live in
different repositories on purpose - one is a labelling contract, the other is
an agent harness - and this module is the only seam between them.

It is read-only and it is keyed by ``(icustay_id, window_id)``, which is the
one thing both sides agree on: oracle's window ids are ``w{end_min:05d}`` and
the status runs carry the same id in ``status.window_id``.

Nothing here reaches the reviewer by default. The console asks for it behind
``--developer``, because a clinician who has seen the agent's answer is no
longer giving an independent one - and that, not the agent's accuracy, is what
the reader study measures.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Optional

#: Where ``run_mimic.py`` writes. Overridable so a second
#: arm - a different model, a different boundary - can be pointed at without
#: moving files around.
DEFAULT_AGENT_DIR = (Path(__file__).resolve().parents[3]
                     / "agent/src/raw/evaluable_outputs/status")
TRACE_DIR = Path(__file__).resolve().parents[3] / "agent/src/raw/traces"
STATUS_MODULE = (Path(__file__).resolve().parents[3]
                 / "agent/src/status_assessment.py")


def current_prompt_version() -> Optional[str]:
    """The status prompt the agent runs with now, read from the port's source.

    Read, not imported: status_assessment pulls in the port's pydantic models
    and its own environment, and this module stays dependency-free.
    """
    try:
        text = STATUS_MODULE.read_text(encoding="utf-8")
    except OSError:
        return None
    found = re.search(r'^STATUS_PROMPT_VERSION\s*=\s*"([^"]+)"', text, flags=re.M)
    return found.group(1) if found else None


def _trace_responses(stem: str) -> list[dict]:
    """The model's own side of each agent call, from the verbatim trace.

    The run JSON records what the agent *did*; the trace records what the model
    said and how long it thought about it. The reasoning summaries are the part
    a developer opens this panel for, so a missing trace degrades to a
    conversation without them rather than to no conversation.
    """
    path = TRACE_DIR / f"{stem}.jsonl"
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("event") == "response" and str(event.get("label", "")).endswith(":tools"):
            out.append(event)
    return out


def _conversation(result: dict, responses: list[dict]) -> list[dict]:
    """The physician's history as a flat list the page can render directly.

    Same pairing as ``tools/render_status_run.py``: assistant turns consume the
    next agent response in order, so each step carries the reasoning that
    produced it.
    """
    steps, index, number = [], 0, 0
    for message in result["conversation"]["icu_physician"]:
        role = message.get("role")
        if role == "system":
            continue
        if message.get("tool_calls"):
            event = responses[index] if index < len(responses) else {}
            index += 1
            number += 1
            for call in message["tool_calls"]:
                function = call["function"]
                steps.append({
                    "kind": "call", "n": number, "tool": function["name"],
                    "said": event.get("content"),
                    "reasoning": [r for r in (event.get("reasoning") or []) if r],
                    "seconds": event.get("seconds"),
                    "reasoning_tokens": (event.get("usage") or {}).get("reasoning_tokens"),
                    "arguments": function.get("arguments"),
                })
            continue
        if role == "tool":
            steps.append({"kind": "result", "tool": message.get("name"),
                          "text": message.get("content") or ""})
            continue
        text = message.get("content")
        if not text:
            continue
        if role == "assistant":
            event = responses[index] if index < len(responses) else {}
            index += 1
            number += 1
            steps.append({"kind": "says", "n": number, "said": text,
                          "reasoning": [r for r in (event.get("reasoning") or []) if r],
                          "seconds": event.get("seconds")})
        else:
            # The first inbound message is the handover packet, not a remark.
            steps.append({"kind": "handover" if not steps else "asked", "text": text})
    return steps


def _block(path: Path, current: Optional[str] = None) -> Optional[dict]:
    try:
        raw = path.read_bytes()
        result = json.loads(raw)
    except (OSError, json.JSONDecodeError):
        return None
    status = result.get("status")
    if not status or not status.get("student"):
        return None
    meta, boundary = result["metadata"], result["boundary"]
    student = status["student"]
    finish = next((e for e in reversed(result.get("tool_log", []))
                   if e["tool"].startswith("Finish")), {})
    arguments = finish.get("arguments") or {}
    responses = _trace_responses(path.stem)
    usage = {"calls": 0, "input": 0, "output": 0, "reasoning": 0, "seconds": 0}
    for event in responses:
        got = event.get("usage") or {}
        usage["calls"] += 1
        usage["seconds"] += int(event.get("seconds") or 0)
        usage["input"] += int(got.get("input_tokens") or 0)
        usage["output"] += int(got.get("output_tokens") or 0)
        usage["reasoning"] += int(got.get("reasoning_tokens") or 0)
    prompt = (meta.get("status_prompt_provenance") or {}).get("status_prompt_version")
    return {
        "icustay_id": meta["icustay_id"],
        "window_id": status["window_id"],
        "window_start_min": status["window_start_min"],
        "window_end_min": status["window_end_min"],
        "model": meta.get("model"),
        "planner_model": meta.get("planner_model"),
        "prompt_version": prompt,
        # The status prompt the port uses now; runs from an earlier one can
        # still offer answers (insufficient_data) the current study does not.
        "current_prompt": current is not None and prompt == current,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "patient_status": student.get("patient_status"),
        "domain_status": student.get("domain_status") or {},
        "acute_problems_assessable": student.get("acute_problems_assessable"),
        "acute_problems": student.get("acute_problems") or [],
        # 1C/1D, from status prompt v10 on; absent (None / []) in earlier runs
        "time_critical": student.get("time_critical"),
        "recommended_actions": student.get("recommended_actions") or [],
        "key_evidence": student.get("key_evidence"),
        "what_would_change_this": student.get("what_would_change_this"),
        "clinical_picture": arguments.get("clinical_picture"),
        "most_informative_missing_data": arguments.get("most_informative_missing_data"),
        "uncertainty": arguments.get("uncertainty"),
        "boundary": {
            "mode": meta.get("boundary_mode"),
            "enforce_storetime": meta.get("enforce_storetime"),
            "grace_minutes": meta.get("assessment_grace_minutes"),
            "accesses": boundary.get("n_accesses"),
            "max_offset_served": boundary.get("max_offset_served"),
            "violations": len(boundary.get("violations") or []),
            "late_entries": len(boundary.get("late_entry_accesses") or []),
        },
        "usage": usage,
        "finished_by_agent": bool(meta.get("finished_by_agent")),
        # since status-v20: None when the agent closed the run itself, else "step_limit" or "tool_call_limit"
        "forced_finish": meta.get("forced_finish"),
        "tools": [e["tool"] for e in result.get("tool_log", [])],
        "conversation": _conversation(result, responses),
        "source_file": str(path),
    }


def load(manifest: dict, agent_dir: Optional[Path] = None) -> dict:
    """``{(alias, window_id): block}`` for every status run that matches a stay.

    A stay with no run simply has no entry; the console renders "no blinded run
    for this window" rather than an empty panel, because the two mean different
    things and the difference is the first question a developer asks.
    """
    directory = Path(agent_dir or DEFAULT_AGENT_DIR)
    if not directory.is_dir():
        return {}
    by_stay = {entry["icustay_id"]: entry["alias"]
               for entry in manifest.get("patients", []) if entry.get("icustay_id")}
    found = {}
    current = current_prompt_version()
    # "_status_none.json" (nobody on the line); "_status.json" in early runs with a simulated patient.
    for path in sorted(directory.glob("case_*_status*.json")):
        # "_armB": the agent with the ML vitals model (evaluation arm B). The console's
        # agent is the agent alone, and an arm-B file would otherwise win the window.
        if "_arm" in path.stem:
            continue
        block = _block(path, current)
        if block is None:
            continue
        alias = by_stay.get(block["icustay_id"])
        if alias is None:
            continue
        found[(alias, block["window_id"])] = block
    return found
