#!/usr/bin/env python
"""The Oracle's data-protection settings on Google Vertex AI, queried read-only, as a page for Appendix H.

    python oracle/bin/vertex_settings_check.py OUT_DIR       # -> OUT_DIR/vertex_settings.json + .html

Three GET requests, no model call and no patient data:
  1. data caching   GET .../projects/P/cacheConfig                         -> "disableCache": true expected
  2. request-response logging
                    GET .../v1beta1/projects/P/locations/global/publishers/google/models/MODEL:fetchPublisherModelConfig
                    Google documents a 404 NOT_FOUND here as "no PublisherModelConfig resource exists and ...
                    request-response logging is in its default disabled state" (docs, "Log requests and responses").
  3. a destination for such logs: GET bigquery/v2/projects/P/datasets (logging on the global endpoint needs an
                    existing BigQuery dataset; none, or the API not enabled, means nowhere to write them)
Training needs no setting (Google's Service Specific Terms); the page states it as panel 3. The fourth panel, the
abuse-monitoring residual risk, was taken off the page (decided 2026-12-07), in
line with the methods statement, which follows the field norm (decision of 2026-10-23). Project identifiers are
shortened on the page (decided 2026-11-19); the JSON keeps them for the record and stays out of git (written to OUT_DIR).
Replaces the German page of 2026-11-19 (decided 2026-12-01: in English; the logging check explained).
"""
import html
import json
import sys
import urllib.error
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
from icu_gold.runner import VERTEX_MODEL, _vertex_request, vertex_project  # noqa: E402

out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "runs" / "vertex_settings"
out.mkdir(parents=True, exist_ok=True)
project = vertex_project()
model = VERTEX_MODEL


def get(url):
    try:
        return 200, _vertex_request(url, project)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode(errors="replace")
        try:
            body = json.loads(body)
        except ValueError:
            pass
        return exc.code, body


checks = {
    "cache": ("GET", f"https://us-central1-aiplatform.googleapis.com/v1/projects/{project}/cacheConfig"),
    "logging": ("GET", f"https://aiplatform.googleapis.com/v1beta1/projects/{project}/locations/global/publishers/"
                       f"google/models/{model}:fetchPublisherModelConfig"),
    "bigquery": ("GET", f"https://bigquery.googleapis.com/bigquery/v2/projects/{project}/datasets"),
}
result = {"checked": datetime.now().astimezone().isoformat(timespec="seconds"), "project": project, "model": model}
for key, (method, url) in checks.items():
    status, body = get(url)
    result[key] = {"method": method, "url": url, "status": status, "body": body}
(out / "vertex_settings.json").write_text(json.dumps(result, indent=1))

short = project[:12] + "…" + project[-3:]


def shorten(text):
    text = str(text).replace(project, short)
    number = ((result["cache"]["body"] or {}).get("name") or "").split("/")
    if len(number) > 1 and number[1].isdigit():
        text = text.replace(number[1], number[1][:4] + "…" + number[1][-3:])
    return text


def pretty(status, body):
    if status == 200:
        return json.dumps(body, indent=2)
    err = body.get("error", {}) if isinstance(body, dict) else {}
    return f"HTTP {status} {err.get('status', '')}\n{err.get('message', body)}".strip()


cache_ok = result["cache"]["status"] == 200 and result["cache"]["body"].get("disableCache") is True
log_ok = result["logging"]["status"] == 404
bq = result["bigquery"]
bq_none = (bq["status"] == 200 and not bq["body"].get("datasets")) or bq["status"] in (403, 404)
bq_text = ("no BigQuery dataset exists in the project" if bq["status"] == 200 and not bq["body"].get("datasets")
           else "the BigQuery API is not even enabled in the project" if bq["status"] in (403, 404)
           else f"{len(bq['body'].get('datasets', []))} BigQuery dataset(s) exist - check them")

cards = [
    ("1", "Data caching: disabled", [(checks["cache"][1], pretty(result["cache"]["status"], result["cache"]["body"]))],
     "Gemini caches prompts for up to 24 hours by default. There is no switch for this in the console, only this API "
     "setting; it applies to the whole project in every region. <b class=ok>disableCache: true</b>. Every Oracle run "
     "queries it before its first request, stops if it is missing and stores the answer in the run folder "
     "(vertex_cache_config.json).", "disableCache"),
    ("2", "Request-response logging: never enabled",
     [(checks["logging"][1], pretty(result["logging"]["status"], result["logging"]["body"])),
      (checks["bigquery"][1], pretty(bq["status"], bq["body"]))],
     "Requests and responses are logged only after logging has been switched on for a model with "
     "<i>setPublisherModelConfig</i>. For this read, Google documents the 404 as the expected answer: it "
     "&ldquo;indicates that no PublisherModelConfig resource exists and that request-response logging is in its default "
     f"disabled state&rdquo;. <b class=ok>No logging</b>. In addition, {html.escape(bq_text)}, and logging on the global "
     "endpoint needs an existing dataset to write to. Grounding with Google Search or Maps is not used.", "404"),
    ("3", "Training on customer data: excluded", [(None, "# no setting needed")],
     "Under Google's Service Specific Terms for generative AI services, Google does not use customer data to train its "
     "models without the customer's permission; this is the default and needs no setting.", None),
]


def card(n, title, calls, text, mark):
    blocks = []
    for url, code in calls:
        code_html = html.escape(shorten(code))
        if mark:
            code_html = code_html.replace(html.escape(f'"{mark}": true'),
                                          f'<mark>{html.escape(chr(34) + mark + chr(34) + ": true")}</mark>')
            code_html = code_html.replace("HTTP 404", "<mark>HTTP 404</mark>")
        req = f'<span class=prompt>$</span> GET {html.escape(shorten(url))}\n\n' if url else ""
        blocks.append(f'<pre class="{"" if url else "comment"}">{req}{code_html}</pre>')
    return f"""<section><h2><span>{n}</span> {html.escape(title)}</h2>
{''.join(blocks)}<p>{text}</p></section>"""


stamp = datetime.fromisoformat(result["checked"]).strftime("%-d %B %Y, %H:%M")
page = f"""<!doctype html><html lang=en><meta charset=utf-8><title>Oracle on Google Vertex AI: data protection settings</title>
<style>
body {{ font-family: -apple-system, "Segoe UI", Helvetica, Arial, sans-serif; background: #eef0f3; margin: 0; padding: 28px 36px; color: #1f2328; }}
h1 {{ font-size: 21px; margin: 0 0 4px; }} .sub {{ color: #57606a; font-size: 13.5px; margin: 0 0 18px; }}
section {{ background: #fff; border: 1px solid #d0d7de; border-radius: 8px; margin: 0 0 14px; overflow: hidden; }}
h2 {{ font-size: 15px; margin: 0; padding: 10px 14px; border-bottom: 1px solid #d0d7de; background: #f6f8fa; }}
h2 span {{ display: inline-block; width: 1.4em; }}
pre + pre {{ border-top: 1px solid #30363d; }}
pre {{ margin: 0; padding: 12px 14px; background: #161b22; color: #e6edf3; font-size: 12.5px; white-space: pre-wrap;
       word-break: break-all; font-family: "SFMono-Regular", Consolas, "Liberation Mono", monospace; }}
pre.comment {{ color: #8b949e; }} .prompt {{ color: #3fb950; }} mark {{ background: #9e6a03; color: #fff; padding: 0 2px; }}
section p {{ margin: 0; padding: 10px 14px; font-size: 13.5px; line-height: 1.5; }} b.ok {{ color: #1a7f37; }}
</style>
<h1>Data protection settings: the Oracle on Google Vertex AI</h1>
<p class=sub>Queried on {stamp} through the Vertex AI and BigQuery APIs (read-only; project identifiers shortened).
Model: {html.escape(model)}, global endpoint, flex tier.</p>
{''.join(card(*c) for c in cards)}
</html>"""
(out / "vertex_settings.html").write_text(page)
print(json.dumps({"cache_disabled": cache_ok, "logging_404": log_ok, "bigquery": bq["status"],
                  "bigquery_datasets": len((bq.get("body") or {}).get("datasets", []) if bq["status"] == 200 else []),
                  "page": str(out / "vertex_settings.html")}, indent=1))
