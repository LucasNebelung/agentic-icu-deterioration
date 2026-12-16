"""Render an llm_compat JSONL trace to a self-contained local HTML file.

Shows, for every API call: the exact parameters sent, the full message history
(system prompt, user turns, assistant turns, tool results), the tools offered,
and everything returned - thinking, content, tool calls, token usage, finish reason.
The run's answer and its boundary audit are in the run JSON (tools/render_status_run.py renders it).

Local file only. The trace contains MIMIC-III patient records, which the PhysioNet
DUA forbids sending to third parties - do not upload the output anywhere.

    python tools/render_trace.py src/raw/traces/case_<icustay_id>_realistic_t510_status_none.jsonl
"""

import html
import json
import sys
from collections import Counter
from pathlib import Path

ROLE_COLORS = {
    "system": ("#6d28d9", "#f5f3ff"),
    "user": ("#047857", "#ecfdf5"),
    "assistant": ("#1d4ed8", "#eff6ff"),
    "tool": ("#b45309", "#fffbeb"),
}


def esc(x):
    return html.escape(str(x) if x is not None else "")


def render_messages(messages, start=0):
    out = []
    for i, m in enumerate(messages):
        if i < start:
            continue
        role = m.get("role", "?")
        fg, bg = ROLE_COLORS.get(role, ("#374151", "#f9fafb"))
        content = m.get("content")
        body = esc(content) if content else "<em>(no content)</em>"
        extra = ""
        if m.get("tool_calls"):
            calls = json.dumps(m["tool_calls"], indent=2)
            extra = f"<div class='sub'><b>tool_calls</b><pre>{esc(calls)}</pre></div>"
        out.append(
            f"<div class='msg' style='border-left:4px solid {fg};background:{bg}'>"
            f"<div class='role' style='color:{fg}'>[{i}] {esc(role)}</div>"
            f"<pre>{body}</pre>{extra}</div>"
        )
    return "\n".join(out)


def main(trace_path: str):
    p = Path(trace_path)
    events = [json.loads(l) for l in p.open(encoding="utf-8") if l.strip()]
    reqs = {e["call_id"]: e for e in events if e["event"] == "request"}
    resps = {e["call_id"]: e for e in events if e["event"] == "response"}
    order = [e["call_id"] for e in events if e["event"] == "request"]

    tin = sum((resps[c].get("usage") or {}).get("prompt_tokens") or 0 for c in resps)
    tout = sum((resps[c].get("usage") or {}).get("completion_tokens") or 0 for c in resps)
    labels = Counter(reqs[c].get("label") for c in order)
    tools_used = Counter(
        tc["name"] for c in resps for tc in (resps[c].get("tool_calls") or [])
    )

    blocks = []
    prev_len = 0
    for n, cid in enumerate(order, 1):
        rq, rs = reqs[cid], resps.get(cid)
        msgs = rq.get("messages") or []
        usage = (rs or {}).get("usage") or {}
        params = (
            f"model={esc(rq.get('model'))} &middot; effort={esc(rq.get('reasoning_effort'))} "
            f"&middot; thinking={esc(rq.get('enable_thinking'))} "
            f"&middot; seed={esc(rq.get('seed'))} &middot; temp={esc(rq.get('temperature_sent'))} "
            f"&middot; tier={esc((rs or {}).get('service_tier_used'))} "
            f"&middot; tools_offered={rq.get('n_tools', 0)}"
        )
        tokline = (
            f"in={usage.get('prompt_tokens')} out={usage.get('completion_tokens')} "
            f"cached={usage.get('cached_tokens')} reasoning={usage.get('reasoning_tokens')} "
            f"finish={(rs or {}).get('finish_reason')}"
        )
        new_msgs = render_messages(msgs, start=prev_len)
        all_msgs = render_messages(msgs, start=0)
        prev_len = len(msgs)

        resp_html = ""
        if rs:
            if rs.get("reasoning"):
                resp_html += (f"<details class='full'><summary>thinking ({len(rs['reasoning']):,} characters)</summary>"
                              f"<pre>{esc(rs['reasoning'])}</pre></details>")
            if rs.get("content"):
                resp_html += f"<div class='msg out'><div class='role'>response content</div><pre>{esc(rs['content'])}</pre></div>"
            for tc in rs.get("tool_calls") or []:
                try:
                    args = json.dumps(json.loads(tc["arguments"]), indent=2)
                except Exception:
                    args = tc["arguments"]
                resp_html += (
                    f"<div class='msg call'><div class='role'>TOOL CALL &rarr; {esc(tc['name'])}</div>"
                    f"<pre>{esc(args)}</pre></div>"
                )
            if not rs.get("content") and not rs.get("tool_calls"):
                resp_html = "<div class='msg out'><em>(empty response)</em></div>"

        blocks.append(f"""
<details class="call" id="call{n}">
  <summary><span class="num">#{n}</span> <span class="lab">{esc(rq.get('label'))}</span>
    <span class="tok">{tokline}</span></summary>
  <div class="params">{params} &middot; call_id={esc(cid)} &middot; {esc(rq.get('ts'))}</div>
  <h4>New in this request ({len(msgs) - (prev_len - len(msgs)) if False else 'delta'})</h4>
  {new_msgs or "<em>(no new messages)</em>"}
  <details class="full"><summary>Full message history sent ({len(msgs)} messages)</summary>{all_msgs}</details>
  <h4>Returned</h4>
  {resp_html}
</details>""")

    doc = f"""<!doctype html><meta charset="utf-8">
<title>agent trace &mdash; {esc(p.name)}</title>
<style>
 body{{font:14px/1.55 -apple-system,Segoe UI,Roboto,sans-serif;margin:0;padding:24px;
      background:#fff;color:#111;max-width:1100px}}
 h1{{font-size:20px;margin:0 0 4px}} .warn{{background:#fef2f2;border-left:4px solid #dc2626;
      padding:10px 14px;margin:14px 0;font-size:13px}}
 .summary{{background:#f3f4f6;padding:12px 16px;border-radius:6px;margin-bottom:20px;font-size:13px}}
 details.call{{border:1px solid #e5e7eb;border-radius:6px;margin:10px 0;background:#fff}}
 details.call>summary{{cursor:pointer;padding:10px 14px;font-weight:600;
      display:flex;gap:12px;align-items:baseline}}
 details.call[open]>summary{{border-bottom:1px solid #e5e7eb}}
 .num{{color:#6b7280;font-variant-numeric:tabular-nums}} .lab{{color:#1d4ed8}}
 .tok{{margin-left:auto;font-weight:400;color:#6b7280;font-size:12px}}
 .params{{padding:8px 14px;color:#6b7280;font-size:12px;background:#fafafa}}
 h4{{margin:14px 14px 6px;font-size:12px;text-transform:uppercase;color:#6b7280;letter-spacing:.04em}}
 .msg{{margin:8px 14px;padding:8px 12px;border-radius:4px}}
 .msg .role{{font-size:11px;font-weight:700;text-transform:uppercase;margin-bottom:4px}}
 .msg.out{{border-left:4px solid #059669;background:#ecfdf5}}
 .msg.call{{border-left:4px solid #dc2626;background:#fef2f2}}
 .msg.call .role,.msg.out .role{{color:#111}}
 pre{{white-space:pre-wrap;word-break:break-word;margin:0;font:12px/1.5 ui-monospace,Menlo,monospace}}
 details.full{{margin:10px 14px}} details.full>summary{{cursor:pointer;font-size:12px;color:#6b7280}}
 .sub{{margin-top:6px}}
</style>
<h1>agent trace &mdash; {esc(p.name)}</h1>
<div class="warn"><b>Contains MIMIC-III patient data.</b> Local viewing only &mdash;
the PhysioNet DUA prohibits sharing this with third parties. Do not upload or host it.</div>
<div class="summary">
 <b>{len(order)}</b> API calls &middot; input <b>{tin:,}</b> tokens &middot; output <b>{tout:,}</b> tokens<br>
 by caller: {esc(dict(labels))}<br>
 tools called: {esc(dict(tools_used))}
</div>
{''.join(blocks)}
"""
    out = p.with_suffix(".html")
    out.write_text(doc, encoding="utf-8")
    print(f"wrote {out}  ({out.stat().st_size/1e6:.1f} MB, {len(order)} calls)")


if __name__ == "__main__":
    main(sys.argv[1])
