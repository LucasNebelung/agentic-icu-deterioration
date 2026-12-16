"""Vertex transport checks with synthetic responses; no model requests."""

import io
import json
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from icu_gold.runner import annotate, run_vertex
from test_pipeline import GOOD, PAYLOAD


class _Reply:
    """A server-sent-event stream: one ``data:`` line per event, then [DONE]."""

    def __init__(self, body):
        self.events = body if isinstance(body, list) else [body]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def __iter__(self):
        for event in self.events:
            if isinstance(event, Exception):
                raise event
            yield f"data: {json.dumps(event)}\n".encode()
            yield b"\n"
        yield b"data: [DONE]\n"


def completion(content):
    return {"modelVersion": "gemini-3.8-flash",
            "candidates": [{"finishReason": "STOP", "content": {"role": "model", "parts": [
                {"text": "thinking out loud", "thought": True}, {"text": content}]}}],
            "usageMetadata": {"promptTokenCount": 900, "candidatesTokenCount": 100,
                              "thoughtsTokenCount": 200, "trafficType": "ON_DEMAND_FLEX"}}


def http_error(code):
    return urllib.error.HTTPError("https://example.invalid", code, "synthetic", {},
                                  io.BytesIO(b'{"error": "synthetic"}'))


class VertexTransportTests(unittest.TestCase):
    def invoke(self, replies, folder=None, **kwargs):
        """Run ``run_vertex`` against a queue of replies (dicts or exceptions)."""
        self.requests, queue = [], list(replies)

        def urlopen(request, timeout):
            self.requests.append(request)
            reply = queue.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return _Reply(reply)

        def gcloud(*args):
            return "synthetic-project" if args[:2] == ("config", "get-value") else "synthetic-token"

        with tempfile.TemporaryDirectory() as tmp, \
                patch("icu_gold.runner._gcloud_value", side_effect=gcloud), \
                patch("icu_gold.runner.urllib.request.urlopen", side_effect=urlopen), \
                patch("icu_gold.runner.time.sleep"), \
                patch.dict("os.environ", {}, clear=False) as env:
            env.pop("VERTEX_PROJECT", None)
            return run_vertex("synthetic", Path(folder or tmp), **kwargs)

    def test_global_flex_request_and_usage(self):
        raw, info = self.invoke([completion('{"ok": true}')])
        request = self.requests[0]
        body = json.loads(request.data)
        headers = {k.lower(): v for k, v in request.header_items()}
        config = body["generationConfig"]
        self.assertEqual(json.loads(raw), {"ok": True})  # thought part left out
        self.assertEqual(request.full_url,
                         "https://aiplatform.googleapis.com/v1/projects/synthetic-project/"
                         "locations/global/publishers/google/models/gemini-3.8-flash"
                         ":streamGenerateContent?alt=sse")
        self.assertEqual(headers["x-vertex-ai-llm-shared-request-type"], "flex")
        self.assertEqual(headers["x-vertex-ai-llm-request-type"], "shared")
        self.assertEqual(headers["x-goog-user-project"], "synthetic-project")
        self.assertEqual(headers["authorization"], "Bearer synthetic-token")
        self.assertEqual(config["thinkingConfig"], {"thinkingLevel": "HIGH", "includeThoughts": True})
        self.assertEqual(config["responseMimeType"], "application/json")
        self.assertIn("responseJsonSchema", config)
        self.assertIs(info["fatal_error"], False)
        self.assertEqual(info["service_tier_used"], "ON_DEMAND_FLEX")
        self.assertEqual(info["usage"]["input_tokens"], 900)
        self.assertEqual(info["usage"]["output_tokens"], 300)
        self.assertEqual(info["usage"]["reasoning_tokens"], 200)

    def test_open_model_uses_the_compatible_endpoint_and_keeps_reasoning(self):
        reply = [
            {"model": "deepseek-ai/deepseek-v4.1-flash-maas",
             "choices": [{"delta": {"reasoning_content": "MAP falls, "}}]},
            {"choices": [{"delta": {"reasoning_content": "pressor rises", "content": '{"ok": '}}]},
            {"choices": [{"delta": {"content": "true}"}, "finish_reason": "stop"}]},
            {"choices": [], "usage": {"prompt_tokens": 50, "completion_tokens": 20,
                                      "extra_properties": {"google": {"traffic_type": "ON_DEMAND"}}}}]
        with tempfile.TemporaryDirectory() as tmp:
            raw, info = self.invoke([reply], folder=tmp,
                                    model="deepseek-ai/deepseek-v4.1-flash-maas", effort="max")
            reasoning = (Path(tmp) / "reasoning.txt").read_text()
        request = self.requests[0]
        body = json.loads(request.data)
        self.assertTrue(request.full_url.endswith("/locations/global/endpoints/openapi/chat/completions"))
        self.assertEqual(body["reasoning_effort"], "max")
        self.assertEqual(body["response_format"]["type"], "json_schema")
        self.assertNotIn("X-vertex-ai-llm-shared-request-type", dict(request.header_items()))
        self.assertEqual(json.loads(raw), {"ok": True})
        self.assertEqual(reasoning, "MAP falls, pressor rises")
        self.assertEqual(info["service_tier_requested"], "standard")
        self.assertEqual(info["usage"]["input_tokens"], 50)
        self.assertEqual(info["service_tier_used"], "ON_DEMAND")

    def test_a_stalled_stream_is_retried(self):
        raw, info = self.invoke([[TimeoutError("timed out")], completion('{"ok": true}')])
        self.assertEqual(json.loads(raw), {"ok": True})
        self.assertEqual([a["outcome"] for a in info["attempts"]], ["TimeoutError", "ok"])

    def test_a_stream_that_ends_mid_thought_is_retried(self):
        cut = {"modelVersion": "gemini-3.8-flash", "candidates": [{"content": {"role": "model",
               "parts": [{"text": "half a thought", "thought": True}]}}]}
        raw, info = self.invoke([[cut], completion('{"ok": true}')])
        self.assertEqual(json.loads(raw), {"ok": True})
        self.assertEqual([a["outcome"] for a in info["attempts"]],
                         ["stream ended without a finish reason", "ok"])

    def test_flex_waits_as_long_as_the_server(self):
        timeouts = []

        def spy(request, timeout):
            timeouts.append(timeout)
            return _Reply(completion('{"ok": true}'))
        with patch("icu_gold.runner._gcloud_value", return_value="synthetic"), \
                patch("icu_gold.runner.urllib.request.urlopen", side_effect=spy):
            run_vertex("synthetic", Path(tempfile.mkdtemp()), timeout=1800)
            run_vertex("synthetic", Path(tempfile.mkdtemp()), timeout=1800, service_tier="standard")
        self.assertEqual(timeouts, [1800, 600])

    def test_flex_is_refused_for_open_models(self):
        with self.assertRaises(ValueError):
            run_vertex("synthetic", Path(tempfile.gettempdir()),
                       model="deepseek-ai/deepseek-v4.1-flash-maas", service_tier="flex")

    def test_blocked_prompt_returns_no_output(self):
        raw, info = self.invoke([{"promptFeedback": {"blockReason": "OTHER"},
                                  "usageMetadata": {"promptTokenCount": 5}}])
        self.assertIsNone(raw)
        self.assertEqual(info["block_reason"], "OTHER")

    def test_throttling_is_retried_on_flex_never_on_standard(self):
        raw, info = self.invoke([http_error(429), completion('{"ok": true}')])
        self.assertEqual(json.loads(raw), {"ok": True})
        self.assertEqual([a["outcome"] for a in info["attempts"]], ["HTTP 429", "ok"])
        for request in self.requests:
            self.assertEqual(dict(request.header_items())
                             .get("X-vertex-ai-llm-shared-request-type"), "flex")

    def test_client_error_is_fatal_and_not_retried(self):
        raw, info = self.invoke([http_error(400)])
        self.assertIsNone(raw)
        self.assertIs(info["fatal_error"], True)
        self.assertEqual(len(self.requests), 1)

    def test_unknown_tier_is_refused(self):
        with self.assertRaises(ValueError):
            run_vertex("synthetic", Path(tempfile.gettempdir()), service_tier="priority")

    def test_one_synthetic_window_through_annotate(self):
        window = next(w for w in GOOD["windows"] if w["window_id"] == "w00060")
        answer = json.dumps({"patient_alias": "t01", "windows": [window]})
        with tempfile.TemporaryDirectory() as tmp:
            patient = Path(tmp) / "t01"
            patient.mkdir()
            (patient / "payload.json").write_text(json.dumps(dict(
                PAYLOAD, windows=[w for w in PAYLOAD["windows"]
                                  if w["window_id"] == "w00060"])))
            with patch("icu_gold.runner.run_vertex",
                       return_value=(answer, {"backend": "vertex", "fatal_error": False})):
                record = annotate(patient, backend="vertex", reuse=False)
        self.assertEqual(record["status"], "valid", record.get("errors"))


if __name__ == "__main__":
    unittest.main()
