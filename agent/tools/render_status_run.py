"""
Render one status run: the verdict beside the teacher's, then the whole
conversation that produced it.

Two things belong on one page here. The label on its own is a word, and a word
is not evidence that the agent looked at anything; the transcript on its own is
long and nobody reads it without a reason to. So the page opens with the
paired verdict - blinded student against hindsight teacher, overall and per
domain - and then shows every step that produced it: what the agent reasoned,
which tool it called and why, and the exact text the tool returned.

    python tools/render_status_run.py src/raw/evaluable_outputs/status/case_..._status.json

Writes two files beside the run: the HTML page, and a plain-text transcript of
the same conversation for reading in a terminal or pasting into a document.
"""

from __future__ import annotations

import html
import json
import os
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC))

#: The four labels are a direction, so each carries a glyph as well as a colour.
#: Colour alone would fail the two readers this page has to serve - a printed
#: thesis figure and anyone who does not separate red from green.
LABELS = {
    "improving":         ("up",   "\u2191", "improving"),
    "stable":            ("flat", "\u2192", "stable"),
    "deteriorating":     ("down", "\u2193", "deteriorating"),
    "insufficient_data": ("unk",  "?",  "insufficient data"),
}

FONTS = ("https://fonts.googleapis.com/css2?"
         "family=IBM+Plex+Mono:wght@400;500&"
         "family=IBM+Plex+Sans:wght@400;500;600&"
         "family=IBM+Plex+Serif:ital,wght@0,400;0,600;1,400&display=swap")

STYLE = """
:root{
  --ground:#f6f9fb; --surface:#fff; --raised:#eef3f7; --ink:#0f1720;
  --muted:#5a6b7a; --faint:#8697a6; --line:#dbe4ec; --rule:#c6d3de;
  --accent:#1f5c8f; --up:#0b7a58; --flat:#4d5c6b; --down:#ad3625; --unk:#856512;
  --sans:"IBM Plex Sans",system-ui,-apple-system,sans-serif;
  --serif:"IBM Plex Serif",Georgia,serif;
  --mono:"IBM Plex Mono",ui-monospace,SFMono-Regular,Menlo,monospace;
}
@media (prefers-color-scheme:dark){ :root:not([data-theme="light"]){
  --ground:#0b1015; --surface:#131b23; --raised:#1a242e; --ink:#e3ebf2;
  --muted:#93a3b3; --faint:#71828f; --line:#243039; --rule:#32404d;
  --accent:#74abdb; --up:#43bd8e; --flat:#94a6b6; --down:#f27f66; --unk:#d5ad44;
}}
:root[data-theme="dark"]{
  --ground:#0b1015; --surface:#131b23; --raised:#1a242e; --ink:#e3ebf2;
  --muted:#93a3b3; --faint:#71828f; --line:#243039; --rule:#32404d;
  --accent:#74abdb; --up:#43bd8e; --flat:#94a6b6; --down:#f27f66; --unk:#d5ad44;
}
*{box-sizing:border-box}
html{-webkit-text-size-adjust:100%}
body{margin:0;background:var(--ground);color:var(--ink);font:400 16px/1.6 var(--sans);
     font-variant-numeric:tabular-nums}
.wrap{max-width:54rem;margin:0 auto;padding-block:2.5rem 6rem;padding-left:1.25rem;
      padding-right:1.25rem;display:flex;flex-direction:column;gap:2.75rem}

/* masthead */
.eyebrow{font:500 .72rem/1.4 var(--mono);letter-spacing:.14em;text-transform:uppercase;
         color:var(--accent);margin:0 0 .6rem}
h1{font:600 2.1rem/1.15 var(--serif);margin:0;text-wrap:balance;letter-spacing:-.01em}
.standfirst{margin:.85rem 0 0;color:var(--muted);max-width:40rem}
.ident{margin:1.25rem 0 0;padding-top:1rem;border-top:1px solid var(--rule);
       font:400 .85rem/1.7 var(--mono);color:var(--muted);
       display:flex;flex-wrap:wrap;gap:.35rem 1.4rem}
.ident b{color:var(--ink);font-weight:500}

h2{font:600 1.05rem/1.3 var(--sans);letter-spacing:.01em;margin:0 0 .25rem}
.lede{margin:0 0 1.1rem;color:var(--muted);font-size:.92rem;max-width:42rem}

/* the face-off */
.faceoff{display:grid;grid-template-columns:1fr 1fr;gap:1px;background:var(--line);
         border:1px solid var(--line);border-radius:4px;overflow:hidden}
.side{background:var(--surface);padding:1.35rem 1.4rem;display:flex;
      flex-direction:column;gap:.7rem}
.side.teacher{background:var(--raised)}
.side h3{margin:0;font:500 .72rem/1.3 var(--mono);letter-spacing:.12em;
         text-transform:uppercase;color:var(--faint)}
.side .sees{font-size:.82rem;color:var(--muted);margin:-.45rem 0 0}
.verdict{font:600 1.5rem/1.1 var(--serif);display:flex;align-items:baseline;gap:.5rem}
.verdict .g{font:500 1.2rem/1 var(--sans)}
.up{color:var(--up)} .flat{color:var(--flat)} .down{color:var(--down)} .unk{color:var(--unk)}
.why{margin:0;font-size:.9rem;color:var(--muted)}

/* domains */
table{width:100%;border-collapse:collapse;margin-top:1.25rem}
caption{text-align:left;font:500 .72rem/1.3 var(--mono);letter-spacing:.12em;
        text-transform:uppercase;color:var(--faint);padding-bottom:.5rem}
th{font:500 .72rem/1.3 var(--mono);letter-spacing:.1em;text-transform:uppercase;
   color:var(--faint);text-align:left;padding:.4rem .7rem .4rem 0;
   border-bottom:1px solid var(--rule)}
td{padding:.6rem .7rem .6rem 0;border-bottom:1px solid var(--line);vertical-align:top;
   font-size:.92rem}
td.domain{font:500 .85rem/1.5 var(--mono);color:var(--ink);white-space:nowrap}
td.mark{text-align:right;white-space:nowrap;font:500 .72rem/1.5 var(--mono);
        letter-spacing:.08em;color:var(--faint)}
td.mark.differ{color:var(--down)}
.chip{font:500 .85rem/1.5 var(--sans);white-space:nowrap}
.chip .g{font-size:.95rem;margin-right:.25rem}
.rat{display:block;color:var(--muted);font-size:.82rem;margin-top:.15rem}

/* facts */
.facts{display:grid;grid-template-columns:repeat(auto-fit,minmax(14rem,1fr));
       gap:1px;background:var(--line);border:1px solid var(--line);border-radius:4px;
       overflow:hidden}
.fact{background:var(--surface);padding:.85rem 1rem}
.fact dt{font:500 .68rem/1.4 var(--mono);letter-spacing:.1em;text-transform:uppercase;
         color:var(--faint);margin:0 0 .2rem}
.fact dd{margin:0;font:400 .9rem/1.45 var(--sans)}
.fact dd .num{font:500 1.15rem/1.2 var(--mono)}
.ok{color:var(--up)} .bad{color:var(--down)}

/* transcript */
.steps{list-style:none;margin:0;padding:0;border-left:1px solid var(--rule)}
.step{position:relative;padding:0 0 1.75rem 1.6rem}
.step::before{content:"";position:absolute;left:-4.5px;top:.55rem;width:8px;height:8px;
              border-radius:50%;background:var(--rule)}
.step.agent::before{background:var(--accent)}
.step.person::before{background:var(--unk)}
.role{font:500 .7rem/1.4 var(--mono);letter-spacing:.12em;text-transform:uppercase;
      color:var(--faint);display:flex;gap:.6rem;align-items:baseline;flex-wrap:wrap}
.role .n{color:var(--rule)}
.role .tool{color:var(--accent)}
.said{margin:.4rem 0 0;font-size:.95rem}
.said.quote{font:400 .95rem/1.65 var(--serif);font-style:italic;color:var(--ink)}
details{margin:.5rem 0 0}
summary{cursor:pointer;font:400 .78rem/1.5 var(--mono);color:var(--faint);
        list-style:none;display:inline-flex;gap:.4rem;align-items:center}
summary::before{content:"\25b8 ";display:inline-block;transition:transform .15s}
details[open]>summary::before{transform:rotate(90deg)}
summary:hover{color:var(--accent)}
.out{margin:.5rem 0 0;padding:.75rem .9rem;background:var(--surface);
     border:1px solid var(--line);border-radius:3px;overflow-x:auto}
.out pre{margin:0;font:400 12.5px/1.6 var(--mono);white-space:pre-wrap;
         word-wrap:break-word;color:var(--muted)}
.out.args pre{white-space:pre}
.readout{background:var(--surface);border:1px solid var(--line);border-radius:4px;
         padding:1.25rem 1.4rem;display:grid;grid-template-columns:12rem 1fr;
         gap:.9rem 1.5rem}
.readout dt{font:500 .72rem/1.5 var(--mono);letter-spacing:.1em;text-transform:uppercase;
            color:var(--faint);margin:0}
.readout dd{margin:0;font-size:.95rem}
@media (max-width:620px){.readout{grid-template-columns:1fr;gap:.25rem 0}
  .readout dd{margin-bottom:.75rem}}
a{color:var(--accent)}
:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
@media (prefers-reduced-motion:reduce){*{transition:none!important}}
@media (max-width:620px){
  .wrap{padding-block:1.75rem 4rem}
  h1{font-size:1.6rem}
  .faceoff{grid-template-columns:1fr}
  table{display:block;overflow-x:auto}
}
"""



def closed_by(meta: dict) -> str:
    """Who closed the run: the agent, or the forced close at one of the two limits (status-v20)."""
    forced = meta.get("forced_finish")
    if forced == "tool_call_limit":
        return "the tool-call limit"
    if forced == "step_limit" or not meta.get("finished_by_agent"):
        return "the step limit"
    return "the agent"

def esc(value) -> str:
    return html.escape("" if value is None else str(value))


def chip(label, big=False) -> str:
    """A direction, as colour AND glyph AND word."""
    cls, glyph, text = LABELS.get(label, ("unk", "\u2014", str(label or "not answered")))
    tag = "div" if big else "span"
    klass = f"verdict {cls}" if big else f"chip {cls}"
    return f'<{tag} class="{klass}"><span class="g">{glyph}</span>{esc(text)}</{tag}>'


def faceoff(status: dict) -> str:
    student = (status.get("student") or {}).get("patient_status") or {}
    oracle = status.get("oracle")
    teacher = (oracle or {}).get("patient_status") or {}
    return f"""<div class="faceoff">
  <div class="side">
    <h3>Student</h3>
    <p class="sees">Only what the chart held at minute {status.get('window_end_min')}.</p>
    {chip(student.get('label'), big=True)}
    <p class="why">{esc(student.get('rationale'))}</p>
  </div>
  <div class="side teacher">
    <h3>Oracle</h3>
    <p class="sees">{"The whole stay, the later notes and the discharge summary."
                    if oracle else "No annotation exists for this window."}</p>
    {chip(teacher.get('label'), big=True) if oracle else ''}
    <p class="why">{esc(teacher.get('rationale'))}</p>
  </div>
</div>"""


def problems_block(status: dict) -> str:
    """The agent's 1B list beside the Oracle's, same fields both sides."""
    def one(title, problems, assessable):
        if assessable is False:
            body = "<p class='why'>Judged unassessable here.</p>"
        elif not problems:
            body = "<p class='why'>None listed for this window.</p>"
        else:
            body = "".join(
                f"<p><b>{esc(p.get('problem_name'))}</b> "
                f"<span class='why'>{esc(p.get('state'))} &middot; {esc(p.get('change'))}"
                f"</span><br><span class='why'>{esc(p.get('rationale'))}</span></p>"
                for p in problems)
        return f"<div class='side'><h3>{esc(title)}</h3>{body}</div>"
    student = status.get("student") or {}
    oracle = status.get("oracle") or {}
    return ("<div class='faceoff'>"
            + one("Student", student.get("acute_problems"),
                  student.get("acute_problems_assessable"))
            + (one("Oracle", oracle.get("acute_problems"), None) if oracle else "")
            + "</div>")


def domain_table(status: dict) -> str:
    oracle = status.get("oracle")
    if not oracle:
        return ""
    student = status.get("student") or {}
    rows = []
    for domain in ("hemodynamic", "respiratory", "renal_metabolic", "neurological"):
        s_dom = (student.get("domain_status") or {}).get(domain) or {}
        o_dom = oracle["domain_status"][domain]
        same = s_dom.get("label") == o_dom["label"]
        rows.append(
            f'<tr><td class="domain">{domain.replace("_", "/")}</td>'
            f'<td>{chip(s_dom.get("label"))}'
            f'<span class="rat">{esc(s_dom.get("rationale"))}</span></td>'
            f'<td>{chip(o_dom["label"])}'
            f'<span class="rat">{esc(o_dom["rationale"])}</span></td>'
            f'<td class="mark{"" if same else " differ"}">'
            f'{"same" if same else "differs"}</td></tr>')
    return ("<table><caption>The four domains, judged separately</caption>"
            "<tr><th>domain</th><th>student</th><th>oracle</th><th></th></tr>"
            + "".join(rows) + "</table>")


def agent_responses(trace_path: Path) -> tuple[list, list, list]:
    """The model's own side of each call, from the verbatim trace."""
    agent, other, planning = [], [], []
    if not trace_path.exists():
        return agent, other, planning
    for line in trace_path.read_text(encoding="utf-8").splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("event") != "response":
            continue
        label = event.get("label") or ""
        (planning if label.startswith("planning")
         else agent if label.endswith(":tools") else other).append(event)
    return agent, other, planning


def reasoning_note(event: dict) -> str:
    # A string since 2026-12-02 (vLLM's reasoning_content); a list of summary items in earlier traces.
    raw = event.get("reasoning") or []
    items = [raw] if isinstance(raw, str) else [i for i in raw if i]
    if not items:
        return ""
    usage = event.get("usage") or {}
    head = f"reasoning &middot; {event.get('seconds')}s"
    if usage.get("reasoning_tokens"):
        head += f" &middot; {usage['reasoning_tokens']:,} tokens"
    body = "\n\n".join(esc(i) for i in items)
    return (f'<details><summary>{head}</summary>'
            f'<div class="out"><pre>{body}</pre></div></details>')


def pretty(arguments: str) -> str:
    try:
        return json.dumps(json.loads(arguments or "{}"), indent=2)
    except json.JSONDecodeError:
        return arguments or ""


def render_conversation(history: list[dict], responses: list[dict]) -> str:
    """The physician's own history, numbered, with the reasoning behind each move."""
    out, index, n = [], 0, 0
    for message in history:
        role = message.get("role")
        if role == "system":
            continue
        if message.get("tool_calls"):
            event = responses[index] if index < len(responses) else {}
            index += 1
            n += 1
            for call in message["tool_calls"]:
                fn = call["function"]
                out.append(
                    f'<li class="step agent"><div class="role"><span class="n">'
                    f'{n:02d}</span><span>agent</span>'
                    f'<span class="tool">calls {esc(fn["name"])}</span></div>'
                    + (f'<p class="said">{esc(event.get("content"))}</p>'
                       if event.get("content") else "")
                    + reasoning_note(event)
                    + '<details><summary>arguments</summary>'
                    f'<div class="out args"><pre>{esc(pretty(fn.get("arguments")))}'
                    '</pre></div></details></li>')
            continue
        if role == "tool":
            name = str(message.get("name"))
            body = str(message.get("content") or "")
            out.append(
                f'<li class="step"><div class="role"><span class="n">&nbsp;&nbsp;</span>'
                f'<span>{esc(name)} returned</span>'
                f'<span class="n">{len(body):,} characters</span></div>'
                f'<details><summary>what the agent read</summary>'
                f'<div class="out"><pre>{esc(body)}</pre></div></details></li>')
            continue
        content = message.get("content")
        if not content:
            continue
        if role == "assistant":
            event = responses[index] if index < len(responses) else {}
            index += 1
            n += 1
            out.append(
                f'<li class="step agent"><div class="role"><span class="n">{n:02d}</span>'
                f'<span>agent speaks</span></div>'
                + reasoning_note(event)
                + f'<p class="said quote">{esc(content)}</p></li>')
        elif not out:
            # The first thing the agent receives is the handover packet, not a
            # remark. Rendering it as dialogue buries the conversation under a
            # page of inventory, so it opens collapsed - but it is the ground
            # truth of what the agent started from and is never summarised.
            out.append(
                '<li class="step"><div class="role"><span class="n">&nbsp;&nbsp;</span>'
                '<span>the handover</span>'
                f'<span class="n">{len(content):,} characters</span></div>'
                '<details><summary>what the agent was given to start with</summary>'
                f'<div class="out"><pre>{esc(content)}</pre></div></details></li>')
        else:
            out.append(
                '<li class="step person"><div class="role">'
                '<span class="n">&nbsp;&nbsp;</span><span>to the agent</span></div>'
                f'<p class="said quote">{esc(content)}</p></li>')
    return '<ol class="steps">' + "\n".join(out) + "</ol>"


def transcript(result: dict, status: dict, responses: list[dict]) -> str:
    """The same conversation as plain text. Nothing is summarised or dropped.

    The HTML page is for reading with the verdict in view; this is for reading
    in a terminal, quoting in a document, or diffing two runs against each
    other - which the rendered page cannot do.
    """
    meta = result["metadata"]
    student = (status.get("student") or {}).get("patient_status") or {}
    oracle = status.get("oracle")
    lines = [
        "=" * 78,
        f"STATUS ASSESSMENT  ICU stay {meta['icustay_id']}  "
        f"window {status.get('window_start_min')}-{status.get('window_end_min')} min "
        f"({status.get('window_id')})",
        f"{meta['care_unit']} / {meta['source_system']}  |  "
        f"{meta['model']}  |  "
        f"boundary {meta['boundary_mode']}, storetime enforced "
        f"{meta['enforce_storetime']}",
        "=" * 78,
        "",
        f"STUDENT (past only)     : {student.get('label')}",
        f"  {student.get('rationale')}",
    ]
    if oracle:
        lines += [f"ORACLE  (whole stay)    : {oracle['patient_status']['label']}"
                  f"   [{oracle['source_run']}/{oracle['alias']}]",
                  f"  {oracle['patient_status']['rationale']}"]
        lines.append("")
        lines.append(f"{'domain':<18}{'student':<20}{'oracle':<20}")
        for domain in ("hemodynamic", "respiratory", "renal_metabolic", "neurological"):
            s_lab = ((status["student"] or {}).get("domain_status") or {}).get(
                domain, {}).get("label")
            o_lab = oracle["domain_status"][domain]["label"]
            mark = "" if s_lab == o_lab else "   <- differ"
            lines.append(f"{domain:<18}{str(s_lab):<20}{o_lab:<20}{mark}")
    lines += ["", "=" * 78, "THE CONVERSATION", "=" * 78, ""]

    index = 0
    for message in result["conversation"]["icu_physician"]:
        role = message.get("role")
        if role == "system":
            continue
        if message.get("tool_calls"):
            event = responses[index] if index < len(responses) else {}
            index += 1
            for call in message["tool_calls"]:
                fn = call["function"]
                if event.get("content"):
                    lines += [f"--- AGENT ------------------------------------------------",
                              event["content"], ""]
                for item in (event.get("reasoning") or []):
                    lines.append(f"    [reasoning] {item}")
                lines += [f"--- AGENT CALLS {fn['name']} "
                          f"{'-' * max(0, 58 - len(fn['name']))}",
                          f"    {fn.get('arguments')}", ""]
            continue
        if role == "tool":
            lines += [f"--- {message.get('name')} RETURNED "
                      f"{'-' * max(0, 52 - len(str(message.get('name'))))}",
                      str(message.get("content")), ""]
            continue
        content = message.get("content")
        if not content:
            continue
        if role == "assistant":
            event = responses[index] if index < len(responses) else {}
            index += 1
            for item in (event.get("reasoning") or []):
                lines.append(f"    [reasoning] {item}")
            lines += ["--- AGENT SAYS -------------------------------------------",
                      content, ""]
        else:
            lines += ["--- TO THE AGENT -----------------------------------------",
                      content, ""]
    return "\n".join(lines)


def main(path: str) -> Path:
    run_path = Path(path)
    result = json.loads(run_path.read_text(encoding="utf-8"))
    meta, boundary = result["metadata"], result["boundary"]
    status = result.get("status") or {}
    traces = os.environ.get("MIRA_MIMIC_TRACES_DIR")  # as run_mimic wrote it
    trace = ((Path(traces) if traces else
              Path(__file__).resolve().parent.parent / "src" / "raw" / "traces")
             / (run_path.stem + ".jsonl"))
    agent, other, planning = agent_responses(trace)

    usage = {"input": 0, "output": 0, "reasoning": 0, "seconds": 0, "calls": 0}
    for event in agent + other + planning:
        got = event.get("usage") or {}
        usage["calls"] += 1
        usage["seconds"] += int(event.get("seconds") or 0)
        usage["input"] += int(got.get("input_tokens") or got.get("prompt_tokens") or 0)
        usage["output"] += int(got.get("output_tokens") or got.get("completion_tokens") or 0)
        usage["reasoning"] += int(got.get("reasoning_tokens") or 0)

    side_effects = sum(len(e.get("side_effects") or []) for e in agent + other + planning)
    violations = len(boundary["violations"])
    oracle = status.get("oracle")
    provenance = meta.get("status_prompt_provenance") or {}

    def fact(term, value, note=""):
        note = f'<br><span style="color:var(--faint);font-size:.8rem">{note}</span>' if note else ""
        return f"<div class='fact'><dt>{term}</dt><dd>{value}{note}</dd></div>"

    facts = "".join([
        fact("nothing from the future",
             f"<span class='num {'ok' if not violations else 'bad'}'>{violations}</span> violations",
             f"{boundary['n_accesses']} reads, latest at minute {boundary['max_offset_served']}"),
        fact("charted but not yet filed",
             f"<span class='num'>{len(boundary['late_entry_accesses'])}</span> rows",
             "inside the window by charttime, withheld on storetime"),
        fact("the agent's own tools",
             f"<span class='num {'ok' if not side_effects else 'bad'}'>{side_effects}</span> used",
             "no shell, no file reads, no search"),
        fact("work",
             f"<span class='num'>{meta.get('tool_calls', meta.get('model_calls'))}</span> tool calls",
             f"{meta['spoken_turns']} turn{'' if meta['spoken_turns'] == 1 else 's'}, closed by "
             f"{closed_by(meta)}"),
        fact("tokens",
             f"<span class='num'>{usage['input']:,}</span> in",
             f"{usage['output']:,} out, {usage['reasoning']:,} of them reasoning"),
        fact("model time",
             f"<span class='num'>{usage['seconds'] // 60}m {usage['seconds'] % 60}s</span>",
             f"over {usage['calls']} calls"),
    ])

    student = status.get("student") or {}
    finish = next((e for e in reversed(result["tool_log"])
                   if e["tool"].startswith("Finish")), {})
    args = finish.get("arguments") or {}
    source_note = ("No oracle annotation exists for this window." if not oracle else
                   f"Teacher: oracle {oracle['source_run']}/{oracle['alias']}"
                   + (f", prompt {oracle['prompt_version']}." if oracle.get("prompt_version")
                      else "."))

    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Which Way Is This Patient Going</title>
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="{FONTS}">
<style>{STYLE}</style></head>
<body><div class="wrap">

<header>
  <p class="eyebrow">agent &middot; blinded status arm</p>
  <h1>Which way is this patient going?</h1>
  <p class="standfirst">One thirty-minute window, judged twice. The agent below had
  the record exactly as it stood at minute {status.get('window_end_min')} and nothing
  after it. The teacher that set the reference label had the whole stay, the notes
  written later, and the discharge summary.</p>
  <p class="ident">
    <span><b>{esc(meta['icustay_id'])}</b> ICU stay</span>
    <span><b>{esc(meta['care_unit'])}</b> {esc(meta['source_system'])}</span>
    <span>window <b>{status.get('window_start_min')}&ndash;{status.get('window_end_min')} min</b>
      ({esc(status.get('window_id'))})</span>
    <span>boundary <b>{esc(meta['boundary_mode'])}</b>, storetime enforced,
      grace <b>{meta['assessment_grace_minutes']} min</b></span>
    <span><b>{esc(meta['model'])}</b></span>
  </p>
</header>

<section>
  <h2>The verdict</h2>
  <p class="lede">{esc(source_note)} Section 1A of the RealICU prompt is carried over
  verbatim (sha256 {esc((provenance.get('section_1a_sha256') or '')[:12])}&hellip;),
  so both arms answered the same question with the same four labels.</p>
  {faceoff(status)}
  {domain_table(status)}
</section>

<section>
  <h2>Acute problems (section 1B)</h2>
{problems_block(status)}

<h2>What the agent made of it</h2>
  <dl class="readout">
    <dt>Clinical picture</dt><dd>{esc(args.get('clinical_picture'))}</dd>
    <dt>Evidence it rests on</dt><dd>{esc(student.get('key_evidence'))}</dd>
    <dt>What would change it</dt><dd>{esc(student.get('what_would_change_this'))}</dd>
    <dt>Most informative gap</dt><dd>{esc(args.get('most_informative_missing_data'))}</dd>
    <dt>Uncertainty</dt><dd>{esc(args.get('uncertainty'))}</dd>
  </dl>
</section>

<section>
  <h2>How the run held</h2>
  <p class="lede">The boundary is the claim this arm makes, so it is measured rather
  than asserted.</p>
  <dl class="facts">{facts}</dl>
</section>

<section>
  <h2>The assessment, step by step</h2>
  <p class="lede">Every model call, in order: what the agent said it was looking for,
  what it reasoned, what it asked for, and the exact text that came back.</p>
  {render_conversation(result['conversation']['icu_physician'], agent)}
</section>

<section>
  <h2>Withheld</h2>
  <p class="lede">Read after the run, from files no tool can reach.</p>
  <details><summary>run record: metadata, boundary audit, paired verdict</summary>
  <div class="out"><pre>{esc(json.dumps({'metadata': meta, 'status': status}, indent=2, default=str))}</pre></div></details>
</section>

</div></body></html>"""

    out = run_path.with_suffix(".html")
    out.write_text(page, encoding="utf-8")
    text_out = run_path.with_suffix(".txt")
    text_out.write_text(transcript(result, status, agent), encoding="utf-8")
    print(f"  status render: {out}")
    print(f"  transcript   : {text_out}")
    return out


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
