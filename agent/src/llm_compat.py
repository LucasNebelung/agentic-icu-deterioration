"""Compatibility + tracing layer between MIRA and gpt-5.6-luna.

MIRA was written for gpt-4o/o1 on /v1/chat/completions. Three things break with
a gpt-5.6 reasoning model; all three were confirmed against the live API:

1. temperature
   MIRA always sends `temperature` (0.05). Luna rejects it:
     "Unsupported value: 'temperature' does not support 0.05 with this model.
      Only the default (1) value is supported."
   -> we drop `temperature` for models that don't support it.

2. function tools + reasoning
   Luna refuses tools on chat completions unless reasoning is switched off:
     "Function tools with reasoning_effort are not supported for gpt-5.6-luna in
      /v1/chat/completions. To use function tools, use /v1/responses or set
      reasoning_effort to none."
   -> requests carrying `tools` get reasoning_effort="none"; requests without
      tools (the REASONING_MODEL planning step) may use a higher effort.

3. SDK age
   pyproject pins openai==1.44.1, which predates `reasoning_effort` and raises
   TypeError on the kwarg. -> passed through `extra_body` instead of upgrading
   the pinned dependency.

Flex tier is handled here too: a 429 "Flex does not have sufficient resources"
is retried with backoff and then falls back to standard, because MIRA's own
retry coverage is incomplete (tool_execs.py had none) and unbounded where it
exists. Per OpenAI's flex guide you are not charged for these failures.

Every call is also appended to a JSONL trace so the full reasoning, tool calls
and tool results of a run can be read back afterwards.
"""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

# Models that reject any temperature other than the default.
_NO_TEMPERATURE_PREFIXES = ("gpt-5", "o1", "o3", "o4")

# `service_tier` and `reasoning_effort` are OpenAI-platform parameters. The
# Gemini OpenAI-compatible endpoint rejects unknown body fields, so both are
# suppressed for non-OpenAI models rather than being sent and retried on error.
_OPENAI_MODEL_PREFIXES = ("gpt-", "o1", "o3", "o4", "chatgpt")


def _is_openai_model(model: str) -> bool:
    return model.lower().startswith(_OPENAI_MODEL_PREFIXES)


#: Self-hosted models (vllm): the sampling values each model card recommends per mode. Since 2026-12-01 they replace
#: MIRA's temperature 0.05. top_k, min_p, repetition_penalty and chat_template_kwargs are vllm extensions of the OpenAI
#: API, so they travel in extra_body; the rest are standard fields. All six sampling values are sent explicitly, so the
#: request alone fixes them.
#:
#: Since 2026-12-03 (thinking only where MIRA reasoned) only the planning call thinks; the agent's own calls
#: (choosing a tool, the answer) run without thinking - MIRA's split of o1 for the plan and GPT-4o for everything else.
#: ``create_completion(thinking=...)`` picks the mode; ``chat_template_kwargs.enable_thinking`` switches it per request.
#: Both chat templates of 2026-12-07 read that switch: Qwen4's (tokenizer-compat/chat_template.jinja; false means
#: reasoning effort "off", true the default "high") and Gemma 4's (true puts <|think|> at the top of the system turn).
#:
#: Profiles (2026-12-07: Qwen4-35B-A3B and MedGemma 2 into probe runs):
#: - qwen: Qwen3.8-27B-FP8 (huggingface.co/Qwen/Qwen3.8-27B-FP8 at c3a462cc, read 2026-11-30 and 2026-12-03) and
#:   Qwen4-35B-A3B-FP8 (at 4d35041f, read 2026-12-07) - both cards give the same two sets.
#: - medgemma: MedGemma 2 (developers.google.com/health-ai-developer-foundations/medgemma/model-card, read
#:   2026-12-07): "Gemma 4 default sampling parameters (temperature=1.0, top_p=0.95, top_k=64)", one set for both
#:   modes; the card names no min-p and no penalties, so those are sent neutral.
VLLM_PROFILES: Dict[str, Dict[str, Dict[str, float]]] = {
    "qwen": {
        "thinking": {"temperature": 1.0, "top_p": 0.95, "presence_penalty": 0.0,
                     "top_k": 20, "min_p": 0.0, "repetition_penalty": 1.0},
        # presence_penalty 0, not the card's 1.5 (2026-12-07, after a fresh review): the penalty lowers every
        # token already generated in the answer, so in Finish each domain label after the first "stable" and the
        # overall label are pushed away from the labels already written. The answer is the measurement; the card
        # (Qwen4-35B-A3B-FP8 at 4d35041f) allows it: "you can adjust the presence_penalty parameter between 0 and 2 to
        # reduce endless repetition". A Finish call cannot be told apart from the other tool turns before it is
        # generated, so every non-thinking call goes without it, as MedGemma's already do.
        "instruct": {"temperature": 0.7, "top_p": 0.8, "presence_penalty": 0.0,
                     "top_k": 20, "min_p": 0.0, "repetition_penalty": 1.0},
    },
    "medgemma": {
        "thinking": {"temperature": 1.0, "top_p": 0.95, "presence_penalty": 0.0,
                     "top_k": 64, "min_p": 0.0, "repetition_penalty": 1.0},
        "instruct": {"temperature": 1.0, "top_p": 0.95, "presence_penalty": 0.0,
                     "top_k": 64, "min_p": 0.0, "repetition_penalty": 1.0},
    },
}
#: The OpenAI API's own sampling fields; the other profile values are vllm extensions (extra_body).
_STANDARD_SAMPLING = ("temperature", "top_p", "presence_penalty")


def vllm_profile(model: str) -> str:
    """The sampling profile of a self-hosted model, from its served name (the Hugging Face repo id)."""
    name = model.lower()
    if "gemma" in name:
        return "medgemma"
    if "qwen" in name:
        return "qwen"
    raise ValueError(f"no sampling profile for the self-hosted model {model!r} (llm_compat.VLLM_PROFILES)")


#: Kept for readers of the earlier names (the Qwen values).
VLLM_SAMPLING_THINKING = {k: VLLM_PROFILES["qwen"]["thinking"][k] for k in _STANDARD_SAMPLING}
VLLM_SAMPLING_INSTRUCT = {k: VLLM_PROFILES["qwen"]["instruct"][k] for k in _STANDARD_SAMPLING}
VLLM_EXTRA_BODY = {k: v for k, v in VLLM_PROFILES["qwen"]["thinking"].items() if k not in _STANDARD_SAMPLING}
VLLM_SAMPLING = VLLM_SAMPLING_THINKING

#: Reasoning effort of the planning call on Qwen4 (its template: xhigh, high, low; unset = the model's default, high).
#: Only for the run-health rule in thesis 3.3 (too many planning calls cut off -> a lower effort); MedGemma 2 has no
#: effort levels, so the setting is refused there rather than silently ignored.
VLLM_PLANNING_EFFORT: Optional[str] = os.getenv("MIRA_MIMIC_VLLM_PLANNING_EFFORT") or None

_FLEX_EXHAUSTED = "does not have sufficient resources"

#: Seconds to wait for one request before giving up on it.
#:
#: Flex has two failure modes and the retry loop below originally handled only
#: one. A 429 "does not have sufficient resources" raises and is retried. A
#: request that is simply *queued* raises nothing at all - it blocks. Observed
#: on this project: a planning call sat for 595 s with no response and no error
#: while the run made no progress, and a second died at a 900 s wall-clock kill.
#: A bounded wait turns the silent mode into the loud one, so the same backoff
#: and standard-tier fallback can handle both.
#:
#: 240 s is well past a normal flex planning call (190 s was the slowest that
#: actually returned) and well short of losing an evening.
FLEX_REQUEST_TIMEOUT: float = float(os.getenv("MIRA_MIMIC_REQUEST_TIMEOUT", "240"))

_trace_lock = threading.Lock()


def _model_rejects_temperature(model: str) -> bool:
    return model.lower().startswith(_NO_TEMPERATURE_PREFIXES)


def _trace_path() -> Optional[Path]:
    raw = os.getenv("MIRA_TRACE_FILE")
    if not raw:
        return None
    p = Path(raw)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _jsonable(obj: Any) -> Any:
    try:
        json.dumps(obj)
        return obj
    except (TypeError, ValueError):
        return repr(obj)


def _write_trace(record: Dict[str, Any]) -> None:
    path = _trace_path()
    if path is None:
        return
    record["ts"] = datetime.now(timezone.utc).isoformat()
    with _trace_lock:
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, default=repr) + "\n")


def create_completion(
    client,
    *,
    model: str,
    messages,
    tools=None,
    tool_choice=None,
    parallel_tool_calls=None,
    temperature=None,
    seed: Optional[int] = None,
    reasoning_effort: Optional[str] = None,
    service_tier: Optional[str] = None,
    max_flex_attempts: int = 4,
    label: str = "",
    thinking: Optional[bool] = None,
    **extra,
):
    """Issue one chat completion, adapting the payload to the target model.

    ``thinking`` matters on the self-hosted model (vllm) only: True or None runs the call in thinking mode (the model's
    default), False without thinking; each mode gets the card's sampling values. Other providers ignore it.

    Returns the raw SDK response so call sites stay unchanged downstream.
    """
    payload: Dict[str, Any] = {"model": model, "messages": messages}

    if tools:
        payload["tools"] = tools
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice
        if parallel_tool_calls is not None:
            payload["parallel_tool_calls"] = parallel_tool_calls

    if temperature is not None and not _model_rejects_temperature(model):
        payload["temperature"] = temperature

    # MIRA used temperature=0.05 for near-determinism; reasoning models force
    # temperature=1, so `seed` is the only remaining variance control. Verified:
    # two seeded calls returned byte-identical text, unseeded calls did not.
    if seed is not None:
        payload["seed"] = seed

    openai_native = _is_openai_model(model)
    body: Dict[str, Any] = {}
    # Tools force reasoning off on chat completions; without tools we may think.
    effort = ("none" if tools else reasoning_effort) if openai_native else None
    if effort is not None:
        body["reasoning_effort"] = effort
    if not openai_native:
        service_tier = None

    payload.update(extra)

    vllm = os.getenv("MIRA_MIMIC_PROVIDER") == "vllm"
    enable_thinking = None
    profile = None
    if vllm:
        # The model card's sampling values win over the caller's (MIRA passes temperature 0.05 everywhere).
        enable_thinking = thinking is not False
        profile = vllm_profile(model)
        values = VLLM_PROFILES[profile]["thinking" if enable_thinking else "instruct"]
        payload.update({k: v for k, v in values.items() if k in _STANDARD_SAMPLING})
        body.update({k: v for k, v in values.items() if k not in _STANDARD_SAMPLING})
        body["chat_template_kwargs"] = {"enable_thinking": enable_thinking}
        if enable_thinking and VLLM_PLANNING_EFFORT:
            if profile != "qwen" or VLLM_PLANNING_EFFORT not in ("xhigh", "high", "low"):
                raise ValueError(f"MIRA_MIMIC_VLLM_PLANNING_EFFORT={VLLM_PLANNING_EFFORT!r}: Qwen4 knows xhigh, "
                                 f"high and low; {model} has no effort levels")
            body["chat_template_kwargs"]["reasoning_effort"] = VLLM_PLANNING_EFFORT

    # Self-hosted Qwen (vllm): a thinking loop can run to the context limit and burn paid GPU
    # minutes. Cap one answer. 2026-12-03: 32,768, the length the model card uses for its agentic coding
    # benchmark (QwenSWEBench), after all four planning calls of the 19.11. pilot ended at 13.3k-16.4k and two were cut
    # off at the earlier 16,384 (empty plans). MIRA set no limit of its own: its planner ran at the model's maximum
    # (o1-preview, the paper's planner: 32,768 output tokens, reasoning included; o1, its repo's config: 100,000). Earlier
    # rationale for 16,384: above the p99.9 of 6,906 luna agent calls (13.3k,
    # median 482; 2026-11-18), so a normal answer never meets it.
    if vllm and "max_tokens" not in payload:
        payload["max_tokens"] = int(os.getenv("MIRA_MIMIC_MAX_TOKENS", "32768"))

    call_id = uuid.uuid4().hex[:12]
    _write_trace({
        "event": "request",
        "call_id": call_id,
        "label": label,
        "model": model,
        "reasoning_effort": effort,
        "enable_thinking": enable_thinking,
        "vllm_profile": profile,
        "chat_template_kwargs_sent": body.get("chat_template_kwargs"),
        "service_tier_requested": service_tier,
        "temperature_sent": payload.get("temperature"),
        "top_p_sent": payload.get("top_p"),
        "top_k_sent": body.get("top_k"),
        "min_p_sent": body.get("min_p"),
        "repetition_penalty_sent": body.get("repetition_penalty"),
        "presence_penalty_sent": payload.get("presence_penalty"),
        "max_tokens_sent": payload.get("max_tokens"),
        "seed": payload.get("seed"),
        "n_tools": len(tools) if tools else 0,
        "tool_names": [t["function"]["name"] for t in tools] if tools else [],
        "messages": _jsonable(messages),
    })

    tier = service_tier
    last_error: Optional[Exception] = None
    attempt_client = (client.with_options(max_retries=0)
                      if hasattr(client, "with_options") else client)

    for attempt in range(max_flex_attempts):
        call_body = dict(body)
        if tier:
            call_body["service_tier"] = tier
        kwargs = dict(payload)
        if call_body:
            kwargs["extra_body"] = call_body
        if FLEX_REQUEST_TIMEOUT > 0:
            kwargs["timeout"] = FLEX_REQUEST_TIMEOUT

        try:
            # max_retries=0 because THIS loop is the retry policy. The SDK
            # defaults to 2 internal retries and an APITimeoutError is
            # retryable, so leaving it on multiplied our own ceiling by three:
            # a 240 s timeout became a 720 s silent wait before the handler
            # below ever saw it, which is why the first version of this guard
            # appeared to do nothing. Two retry loops stacked is not twice as
            # robust, it is one loop with the wrong constant.
            response = attempt_client.chat.completions.create(**kwargs)
        except Exception as exc:  # noqa: BLE001 - inspected below
            last_error = exc
            text = str(exc)
            name = type(exc).__name__

            # Three distinct failures, one loop.
            #
            # `timed_out` and `_FLEX_EXHAUSTED` are the same problem from two
            # angles - flex will not serve this call - and both want a backoff
            # and then the standard tier.
            #
            # `transient` is different and is NOT tier-related: a DNS blip, a
            # dropped connection, a 5xx. The SDK used to retry these on its own,
            # but this loop sets max_retries=0 to stop it multiplying the
            # timeout above, which means transient failures became fatal. One
            # DNS failure ("Temporary failure in name resolution") killed a run
            # 27 minutes in. Owning the timeout means owning these too.
            timed_out = "timeout" in name.lower() or "timed out" in text.lower()
            transient = (
                name in ("APIConnectionError", "APITimeoutError", "InternalServerError",
                         "RateLimitError", "APIStatusError")
                or "connection error" in text.lower()
                or "name resolution" in text.lower()
                or "502" in text or "503" in text or "504" in text
            )
            is_flex_out = tier == "flex" and (_FLEX_EXHAUSTED in text or timed_out)
            if transient and not is_flex_out and attempt < max_flex_attempts - 1:
                wait = min(2 ** attempt, 8)
                _write_trace({"event": "transient_retry", "call_id": call_id,
                              "attempt": attempt, "wait_s": wait,
                              "error_type": name, "detail": text[:300]})
                time.sleep(wait)
                continue
            if is_flex_out and attempt < max_flex_attempts - 1:
                # Not billed for these. Back off, then drop to standard.
                wait = min(2 ** attempt, 8)
                if attempt == max_flex_attempts - 2:
                    _write_trace({"event": "flex_fallback", "call_id": call_id,
                                  "attempt": attempt,
                                  "reason": "timeout" if timed_out else "exhausted",
                                  "detail": text[:300]})
                    tier = None
                else:
                    _write_trace({"event": "flex_retry", "call_id": call_id,
                                  "attempt": attempt, "wait_s": wait,
                                  "reason": "timeout" if timed_out else "exhausted",
                                  "detail": text[:300]})
                time.sleep(wait)
                continue
            _write_trace({"event": "error", "call_id": call_id,
                          "error_type": type(exc).__name__, "detail": text[:1000]})
            raise

        msg = response.choices[0].message
        usage = response.usage
        details = getattr(usage, "completion_tokens_details", None)
        # 2026-12-02: vllm's reasoning parser puts the model's thinking in its own field (reasoning_content; newer
        # servers also call it reasoning) and a call cut off at max_tokens ends with finish_reason "length". Both are
        # kept, so every raw response is stored and cut-off answers count in the run-health check.
        thinking = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None)
        if thinking is None and getattr(msg, "model_extra", None):
            thinking = msg.model_extra.get("reasoning_content") or msg.model_extra.get("reasoning")
        _write_trace({
            "event": "response",
            "call_id": call_id,
            "label": label,
            "service_tier_used": getattr(response, "service_tier", None),
            "system_fingerprint": getattr(response, "system_fingerprint", None),
            "attempt": attempt,
            "finish_reason": getattr(response.choices[0], "finish_reason", None),
            "reasoning": thinking,
            "content": msg.content,
            "tool_calls": [
                {"name": tc.function.name, "arguments": tc.function.arguments}
                for tc in (msg.tool_calls or [])
            ],
            "usage": {
                "prompt_tokens": getattr(usage, "prompt_tokens", None),
                "completion_tokens": getattr(usage, "completion_tokens", None),
                "reasoning_tokens": getattr(details, "reasoning_tokens", None),
                "cached_tokens": getattr(
                    getattr(usage, "prompt_tokens_details", None), "cached_tokens", None
                ),
            },
        })
        return response

    assert last_error is not None
    raise last_error


def trace_tool_result(call_id: str, name: str, result: Any) -> None:
    """Record what a tool actually returned to the agent."""
    _write_trace({"event": "tool_result", "call_id": call_id,
                  "tool": name, "result": _jsonable(result)})
