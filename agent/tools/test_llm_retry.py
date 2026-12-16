"""
Exercise every failure mode of the retry loop with a fake client.

Written after three bugs in a row in this loop, two of them introduced while
fixing the previous one:

  * no request timeout at all, so a queued flex call blocked forever;
  * a 240 s timeout that did nothing, because the SDK's own ``max_retries=2``
    retried it twice before our handler saw it;
  * ``max_retries=0`` fixing that and silently removing the SDK's retry of
    *transient* errors, so one DNS failure killed a 27-minute run.

Each of those was found by a run dying, not by a test. The pattern is the bug.
No network, no key, runs in under a second.

    python tools/test_llm_retry.py
"""

from __future__ import annotations

import os
import sys
import types
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC))

os.environ.setdefault("MIRA_TRACE_FILE", "")
import llm_compat  # noqa: E402


class APITimeoutError(Exception): pass
class APIConnectionError(Exception): pass
class RateLimitError(Exception): pass


def _response(tier="flex"):
    msg = types.SimpleNamespace(content="ok", tool_calls=None)
    usage = types.SimpleNamespace(prompt_tokens=10, completion_tokens=5,
                                  completion_tokens_details=None)
    return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)],
                                 usage=usage, service_tier=tier,
                                 system_fingerprint="fp")


class FakeClient:
    """Raises a scripted sequence, then succeeds. Records every attempt."""

    def __init__(self, script):
        self.script, self.calls = list(script), []
        outer = self

        class Completions:
            def create(self, **kwargs):
                outer.calls.append({
                    "service_tier": (kwargs.get("extra_body") or {}).get("service_tier"),
                    "timeout": kwargs.get("timeout"),
                    "max_retries_on_client": getattr(outer, "_max_retries", None),
                    "max_tokens": kwargs.get("max_tokens"),
                    "temperature": kwargs.get("temperature"),
                    "top_p": kwargs.get("top_p"),
                    "presence_penalty": kwargs.get("presence_penalty"),
                    "extra_body": kwargs.get("extra_body") or {},
                })
                if outer.script:
                    exc = outer.script.pop(0)
                    if exc is not None:
                        raise exc
                return _response()

        self.chat = types.SimpleNamespace(completions=Completions())

    def with_options(self, **kw):
        self._max_retries = kw.get("max_retries")
        return self


def run(script):
    client = FakeClient(script)
    try:
        llm_compat.create_completion(
            client, model="gpt-5.6-luna", messages=[{"role": "user", "content": "x"}],
            service_tier="flex", reasoning_effort="high", label="test")
        return client.calls, None
    except Exception as exc:  # noqa: BLE001
        return client.calls, exc


FAILURES = []


def expect(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))
    if not cond:
        FAILURES.append(name)


def main() -> None:
    print("retry-loop behaviour, no network\n")

    calls, err = run([None])
    expect("succeeds first try", err is None and len(calls) == 1)
    expect("a timeout ceiling is always sent", calls[0]["timeout"] == llm_compat.FLEX_REQUEST_TIMEOUT,
           f"timeout={calls[0]['timeout']}")
    expect("SDK retries disabled so ours is the only loop",
           calls[0]["max_retries_on_client"] == 0)
    expect("flex is requested", calls[0]["service_tier"] == "flex")

    calls, err = run([APITimeoutError("Request timed out."), None])
    expect("a flex timeout is retried, not raised", err is None and len(calls) == 2)

    calls, err = run([APIConnectionError("Connection error."), None])
    expect("a connection error is retried", err is None and len(calls) == 2,
           f"{len(calls)} calls, err={type(err).__name__ if err else None}")

    calls, err = run([APIConnectionError("[Errno -3] Temporary failure in name resolution"), None])
    expect("the exact DNS failure that killed a run is retried",
           err is None and len(calls) == 2)

    calls, err = run([RateLimitError("429 does not have sufficient resources"), None])
    expect("flex exhaustion is retried", err is None and len(calls) == 2)

    # Flex that never answers must end up on the standard tier rather than fail.
    calls, err = run([APITimeoutError("timed out")] * 3 + [None])
    tiers = [c["service_tier"] for c in calls]
    expect("persistent flex stalling falls back to standard",
           err is None and tiers[-1] is None, f"tiers={tiers}")

    # A non-retryable error must surface immediately, not be swallowed.
    class BadRequest(Exception): pass
    calls, err = run([BadRequest("400 invalid schema"), None])
    expect("a real error is raised, not retried away",
           err is not None and len(calls) == 1,
           f"{len(calls)} calls, err={type(err).__name__ if err else None}")

    # Exhausting every attempt must raise, not return None.
    calls, err = run([APIConnectionError("down")] * 10)
    expect("gives up loudly after max attempts", err is not None,
           f"{len(calls)} calls, err={type(err).__name__ if err else None}")

    # Self-hosted Qwen: one answer is capped so a thinking loop cannot burn GPU hours (2026-11-18).
    calls, err = run([None])
    expect("no answer cap on the metered API path", calls[0]["max_tokens"] is None)
    os.environ["MIRA_MIMIC_PROVIDER"] = "vllm"
    try:
        client = FakeClient([None])
        llm_compat.create_completion(client, model="Qwen/Qwen3.8-27B-FP8",
                                     messages=[{"role": "user", "content": "x"}], label="test")
        expect("vllm answers are capped at 32,768 tokens", client.calls[0]["max_tokens"] == 32768,
               f"max_tokens={client.calls[0]['max_tokens']}")
        # 2026-12-03: thinking per call - the agent's calls without it, the planning call with it, each with the
        # model card's sampling values for its mode.
        sent = {}
        for thinking in (False, True):
            client = FakeClient([None])
            llm_compat.create_completion(client, model="Qwen/Qwen3.8-27B-FP8", thinking=thinking,
                                         messages=[{"role": "user", "content": "x"}], label="test")
            sent[thinking] = client.calls[0]
        off, on = sent[False], sent[True]
        expect("thinking off is sent as enable_thinking false",
               off["extra_body"].get("chat_template_kwargs") == {"enable_thinking": False})
        expect("thinking on is sent as enable_thinking true",
               on["extra_body"].get("chat_template_kwargs") == {"enable_thinking": True})
        expect("non-thinking calls use the card's instruct values, presence penalty 0 (2026-12-07)",
               (off["temperature"], off["top_p"], off["presence_penalty"], off["extra_body"].get("top_k"),
                off["extra_body"].get("min_p"), off["extra_body"].get("repetition_penalty")) == (0.7, 0.8, 0.0, 20, 0.0, 1.0),
               str(off))
        expect("thinking calls use the card's thinking values",
               (on["temperature"], on["top_p"], on["presence_penalty"], on["extra_body"].get("top_k"),
                on["extra_body"].get("min_p"), on["extra_body"].get("repetition_penalty")) == (1.0, 0.95, 0.0, 20, 0.0, 1.0),
               str(on))

        # 2026-12-07: one profile per model card. Qwen4 has Qwen3.8's values; MedGemma 2 one Gemma 4 set for both modes.
        def values(sent):
            eb = sent["extra_body"]
            return (sent["temperature"], sent["top_p"], sent["presence_penalty"], eb.get("top_k"), eb.get("min_p"),
                    eb.get("repetition_penalty"))

        def call(model, thinking):
            client = FakeClient([None])
            llm_compat.create_completion(client, model=model, thinking=thinking,
                                         messages=[{"role": "user", "content": "x"}], label="test")
            return client.calls[0]

        q_off, q_on = call("Qwen/Qwen4-35B-A3B-FP8", False), call("Qwen/Qwen4-35B-A3B-FP8", True)
        expect("Qwen4 gets the Qwen card's values in both modes",
               values(q_off) == (0.7, 0.8, 0.0, 20, 0.0, 1.0) and values(q_on) == (1.0, 0.95, 0.0, 20, 0.0, 1.0),
               f"{values(q_off)} / {values(q_on)}")
        expect("Qwen4: the thinking switch alone, effort left at the model's default",
               q_off["extra_body"]["chat_template_kwargs"] == {"enable_thinking": False}
               and q_on["extra_body"]["chat_template_kwargs"] == {"enable_thinking": True})
        g_off, g_on = call("google/medgemma-2-26B-A4B-it", False), call("google/medgemma-2-26B-A4B-it", True)
        expect("MedGemma 2 gets Gemma 4's defaults in both modes",
               values(g_off) == values(g_on) == (1.0, 0.95, 0.0, 64, 0.0, 1.0), f"{values(g_off)} / {values(g_on)}")
        expect("MedGemma 2: thinking switched per call",
               g_off["extra_body"]["chat_template_kwargs"] == {"enable_thinking": False}
               and g_on["extra_body"]["chat_template_kwargs"] == {"enable_thinking": True})
        try:
            call("some-org/unknown-model", True)
            expect("an unknown self-hosted model is refused", False)
        except ValueError:
            expect("an unknown self-hosted model is refused", True)
        # The run-health fallback of thesis 3.3: a lower effort for the planning call, Qwen4 only.
        llm_compat.VLLM_PLANNING_EFFORT = "low"
        try:
            low_on, low_off = call("Qwen/Qwen4-35B-A3B-FP8", True), call("Qwen/Qwen4-35B-A3B-FP8", False)
            expect("a set planning effort goes to Qwen4's thinking calls only",
                   low_on["extra_body"]["chat_template_kwargs"] == {"enable_thinking": True, "reasoning_effort": "low"}
                   and low_off["extra_body"]["chat_template_kwargs"] == {"enable_thinking": False})
            try:
                call("google/medgemma-2-26B-A4B-it", True)
                expect("a planning effort on MedGemma 2 is refused", False)
            except ValueError:
                expect("a planning effort on MedGemma 2 is refused", True)
        finally:
            llm_compat.VLLM_PLANNING_EFFORT = None
    finally:
        os.environ.pop("MIRA_MIMIC_PROVIDER", None)

    print(f"\n{'ALL PASS' if not FAILURES else 'FAILURES: ' + ', '.join(FAILURES)}")
    sys.exit(1 if FAILURES else 0)


if __name__ == "__main__":
    main()
