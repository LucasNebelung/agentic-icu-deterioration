"""Post hoc (2026-12-11, review question 3): whole runs of Agent A and Agent B side by side. Existing official runs
only (Qwen4, official_v2_qwen4); nothing is computed against the reference beyond selecting the windows and counting
the windows of the same cell (reference, model's call, A, B; binary) for the page's header.

Default windows: three where the model missed a deterioration, Agent A caught it and Agent B followed the model
(one per organ system), and one where Agent B withdrew a false alarm of Agent A on the model's right all-clear.

Per window one local HTML page: the reference (Oracle) with its rationale per organ system, the model's reading, both
arms' answers, then both conversations in full: every tool call with its arguments, every tool output, the planner's
thinking and the final answer. MIMIC-III records are inside: local file only, never upload it.

    python3 results/posthoc_case_traces.py                     # the default windows
    python3 results/posthoc_case_traces.py p107:630 ...        # any window(s), alias:minute (official_v2_test_agent)

Patients are named by their alias in the official test set; the stay ids come from the local manifest.
"""
import ast
import glob
import html
import json
import re
import sys
from pathlib import Path


def _stay_of(run_set, alias_prefix):
    """icustay_id of a patient of a local official set (oracle/runs/<set>/manifest.json), by its alias."""
    root = next(p for p in Path(__file__).resolve().parents if (p / "oracle").is_dir())
    man = json.loads((root / "oracle" / "runs" / run_set / "manifest.json").read_text())
    pts = man["patients"] if isinstance(man["patients"], list) else list(man["patients"].values())
    return next(int(p["icustay_id"]) for p in pts if p["alias"].split("_")[0] == alias_prefix)


REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "agent/src/raw/evaluable_outputs/official_v2_qwen4"
TRACES = REPO / "agent/src/raw/traces_official_v2_qwen4"
OUT = REPO / "results/output/posthoc_case_traces"
DOMAINS = ("hemodynamic", "respiratory", "renal_metabolic", "neurological")
DOM_NAMES = {"hemodynamic": "Haemodynamic", "respiratory": "Respiratory", "renal_metabolic": "Renal / metabolic",
             "neurological": "Neurological"}
DEFAULT_ALIASES = [("p238", 870), ("p157", 270), ("p295", 390), ("p107", 630)]
NOTES = {
    ("p107", 630): "Haemodynamic, the organ system of most of A's false alarms in this cell (46 of 89). A calls it "
                   "deteriorating; B, with the model's all-clear, does not and "
                   "matches the Oracle in every organ system.",
    ("p238", 870): "Haemodynamic. B's organ systems drop the deterioration altogether (all stable).",
    ("p157", 270): "Neurological. B marks the same two organ systems deteriorating as A, yet calls the patient stable.",
    ("p295", 390): "Respiratory. B keeps the respiratory deterioration in its organ systems, yet calls the patient stable.",
}
_TEST_SET = "official_v2_test_agent"


def _stay(token):
    return _stay_of(_TEST_SET, token) if str(token).startswith("p") else int(token)


DEFAULT = [(_stay(a), m) for a, m in DEFAULT_ALIASES] if (REPO / "oracle/runs" / _TEST_SET).exists() else []
NOTES = {(_stay(a), m): v for (a, m), v in NOTES.items()} if DEFAULT else {}

GLYPH = {"deteriorating": ("down", "&#8595; deteriorating"), "stable": ("flat", "&#8594; stable"),
         "improving": ("up", "&#8593; improving"), "insufficient_data": ("unk", "? insufficient")}


def esc(x):
    return html.escape("" if x is None else str(x))


def md(text):
    """Tool text is light markdown: keep line breaks, render **bold** and `code`."""
    t = esc(text)
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"`([^`]+)`", r"<code>\1</code>", t)
    return t


def label(l):
    cls, txt = GLYPH.get(l, ("unk", esc(l)))
    return f"<span class='lab {cls}'>{txt}</span>"


def hm(minutes):
    return f"{int(minutes) // 60}:{int(minutes) % 60:02d}"


def load(stay, t, arm):
    suffix = "_armB" if arm == "B" else ""
    run = RUNS / f"case_{stay}_realistic_t{t}_status_none{suffix}.json"
    trace = TRACES / f"case_{stay}_realistic_t{t}_status_none{suffix}.jsonl"
    d = json.load(open(run))
    events = [json.loads(line) for line in open(trace)]
    thinking = [e.get("reasoning") or "" for e in events if e["event"] == "response" and e.get("label") == "planning"]
    usage = [e.get("usage") or {} for e in events if e["event"] == "response"]
    return d, thinking, usage


def context_of_selection():
    """Every window's binary cell (reference, model's call, A, B), recomputed from the runs so each header states its cell."""
    runs = {}
    for f in glob.glob(str(RUNS / "case_*.json")):
        d = json.load(open(f))
        m = d["metadata"]
        runs[((m["icustay_id"], m["prediction_time_minutes"]), m.get("arm") or "A")] = d
    det = lambda l: l == "deteriorating"
    tools = lambda r: {x["tool"] for x in r["tool_log"]} - {"Plan", "Finish", "DeteriorationModel"}
    out = {}
    for k in sorted({k for k, _ in runs}):
        a, b = runs.get((k, "A")), runs.get((k, "B"))
        if not a or not b:
            continue
        try:
            la, lb = a["status"]["student"]["patient_status"]["label"], b["status"]["student"]["patient_status"]["label"]
        except Exception:
            continue
        if la is None or lb is None:
            continue
        ref = b["status"]["oracle"]["patient_status"]["label"]
        call = next(x for x in b["tool_log"] if x["tool"] == "DeteriorationModel")["data"]["call"]
        out[k] = dict(cell=(det(ref), det(call), det(la), det(lb)), same_tools=tools(b) >= tools(a),
                      b_kept=any(det(b["status"]["student"]["domain_status"][x]["label"]) for x in DOMAINS),
                      a_kept=any(det(a["status"]["student"]["domain_status"][x]["label"]) for x in DOMAINS))
    return out


def cell_text(k, ctx):
    ref, call, a, b = ctx[k]["cell"]
    win = [w for w in ctx.values() if w["cell"] == ctx[k]["cell"]]
    n, same = len(win), sum(w["same_tools"] for w in win)
    say = lambda x: "deteriorating" if x else "not deteriorating"
    txt = (f"It is one of the {n} windows of the official Qwen4 runs in which the Oracle says {say(ref)}, the model's call "
           f"{say(call)}, Agent A {say(a)} and Agent B {say(b)} (thesis Figure 9 by the model's call; "
           f"{'Agent B right, Agent A wrong' if b == ref and a != ref else 'Agent A right, Agent B wrong' if a == ref and b != ref else 'both arms the same'}).")
    if b != ref and not b:
        txt += (f" In {sum(w['b_kept'] for w in win)} of the {n} Agent B still marks at least one organ system deteriorating "
                f"but calls the patient not deteriorating.")
    if b == ref and not b:
        txt += f" In {sum(w['b_kept'] for w in win)} of the {n} Agent B still marks at least one organ system deteriorating."
    return txt + f" In {same} of the {n} Agent B read every record tool that Agent A read."


def status_cells(s):
    return [label(s["patient_status"]["label"])] + [label(s["domain_status"][x]["label"]) for x in DOMAINS]


def answer_block(s):
    rows = "".join(f"<tr><th>{DOM_NAMES[x]}</th><td>{label(s['domain_status'][x]['label'])}</td>"
                   f"<td>{esc(s['domain_status'][x].get('rationale'))}</td></tr>" for x in DOMAINS)
    probs = "".join(f"<li><b>{esc(p.get('problem_name'))}</b> <span class='muted'>({esc(p.get('domain'))}, "
                    f"{esc(p.get('state'))}, {esc(p.get('change'))})</span><br>{esc(p.get('rationale'))}</li>"
                    for p in (s.get("acute_problems") or []))
    extra = ""
    for key, name in (("key_evidence", "Key evidence"), ("what_would_change_this", "What would change this")):
        if s.get(key):
            extra += f"<p><b>{name}:</b> {esc(s[key])}</p>"
    return (f"<p>{label(s['patient_status']['label'])} {esc(s['patient_status'].get('rationale'))}</p>"
            f"<table class='dom'>{rows}</table>{extra}"
            + (f"<details><summary>Acute problems ({len(s.get('acute_problems') or [])})</summary><ul>{probs}</ul></details>"
               if probs else ""))


def conversation(d, thinking, arm):
    msgs = d["conversation"]["icu_physician"]
    out, step, plan_i = [], 0, 0
    out.append(f"<details class='sys'><summary>System prompt ({len(msgs[0]['content']):,} characters, identical in both arms)"
               f"</summary><div class='txt'>{md(msgs[0]['content'])}</div></details>")
    handover = msgs[1]["content"]
    if arm == "B":
        handover = md(handover).replace("Decision support:", "<mark>Decision support:</mark>")
    else:
        handover = md(handover)
    out.append(f"<div class='card user'><div class='hd'>Handover (user turn)</div><div class='txt'>{handover}</div></div>")
    for m in msgs[2:]:
        if m["role"] == "assistant":
            if m.get("content"):
                out.append(f"<div class='card call'><div class='hd'>Agent text</div><div class='txt'>{md(m['content'])}</div></div>")
            calls = m.get("tool_calls") or []
            if isinstance(calls, str):
                calls = ast.literal_eval(calls)  # stored as the repr of the list the client sent
            for c in calls:
                step += 1
                name = c["function"]["name"]
                try:
                    args = json.loads(c["function"]["arguments"] or "{}")
                except json.JSONDecodeError:
                    args = {"raw": c["function"]["arguments"]}
                if name == "Finish":
                    body = ""
                elif args:
                    body = "".join(f"<div class='arg'><span class='muted'>{esc(k)}:</span> {md(v)}</div>" for k, v in args.items())
                else:
                    body = "<div class='muted'>(no arguments)</div>"
                out.append(f"<div class='card call'><div class='hd'>Step {step} &middot; calls <b>{esc(name)}</b></div>{body}")
        elif m["role"] == "tool":
            name = m.get("name")
            content = m.get("content") or ""
            if name == "Finish":
                out.append(f"<details class='res'><summary>Finish returned ({len(content):,} characters)</summary>"
                           f"<div class='txt'>{md(content)}</div></details></div>")
                continue
            think = ""
            if name == "Plan" and plan_i < len(thinking):
                t = thinking[plan_i]
                plan_i += 1
                if t:
                    think = (f"<details class='think'><summary>Planner's thinking ({len(t):,} characters)</summary>"
                             f"<div class='txt'>{esc(t)}</div></details>")
            is_open = " open" if name == "Plan" else ""
            out.append(f"{think}<details class='res'{is_open}><summary>{esc(name)} returned ({len(content):,} characters)"
                       f"</summary><div class='txt'>{md(content)}</div></details></div>")
    out.append(f"<div class='card final'><div class='hd'>Final answer of Agent {arm}</div>{answer_block(d['status']['student'])}</div>")
    return "\n".join(out), step


def page(stay, t, ctx):
    a, think_a, use_a = load(stay, t, "A")
    b, think_b, use_b = load(stay, t, "B")
    h = b["handoff"]
    o = b["status"]["oracle"]
    model = next(x for x in b["tool_log"] if x["tool"] == "DeteriorationModel")
    p = model["data"]["p"]
    conv_a, n_a = conversation(a, think_a, "A")
    conv_b, n_b = conversation(b, think_b, "B")
    gen = lambda u: sum((x.get("completion_tokens") or 0) for x in u)
    start, end = o["window_start_min"], o["window_end_min"]
    head_rows = "".join(
        f"<tr><th>{who}</th>{''.join(f'<td>{c}</td>' for c in cells)}</tr>"
        for who, cells in (("Oracle (reference, hindsight)", status_cells(o)),
                           ("LightGBM", [label(model['data']['call'])] + ["<span class='muted'>&ndash;</span>"] * 4),
                           ("Agent A (without the reading)", status_cells(a["status"]["student"])),
                           ("Agent B (with the reading)", status_cells(b["status"]["student"]))))
    oracle_dom = "".join(f"<tr><th>{DOM_NAMES[x]}</th><td>{label(o['domain_status'][x]['label'])}</td>"
                         f"<td>{esc(o['domain_status'][x].get('rationale'))}</td></tr>" for x in DOMAINS)
    oracle_probs = "".join(f"<li><b>{esc(q.get('problem_name'))}</b> <span class='muted'>({esc(q.get('domain'))}, "
                           f"{esc(q.get('state'))}, {esc(q.get('change'))})</span><br>{esc(q.get('rationale'))}</li>"
                           for q in (o.get("acute_problems") or []))
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<title>Case {stay} · {hm(start)}–{hm(end)} · A vs B (Qwen4)</title>
<style>
body{{font:14px/1.45 system-ui,-apple-system,Segoe UI,sans-serif;margin:0;background:#f6f7f9;color:#1f2933}}
header{{background:#121212;color:#eee;padding:16px 24px}} header h1{{margin:0 0 4px;font-size:20px}}
header .sub{{color:#aab;font-size:13px}} main{{padding:16px 24px;max-width:1700px;margin:auto}}
.box{{background:#fff;border:1px solid #dde1e6;border-radius:8px;padding:12px 16px;margin:0 0 14px}}
table{{border-collapse:collapse}} th,td{{text-align:left;vertical-align:top;padding:4px 10px;border-bottom:1px solid #eceff2}}
.sum th{{white-space:nowrap}} .dom th{{white-space:nowrap;width:130px}} .dom td:first-of-type{{white-space:nowrap}}
.lab{{display:inline-block;padding:1px 7px;border-radius:10px;font-size:12px;font-weight:600;white-space:nowrap}}
.down{{background:#fde2e1;color:#9b1c1c}} .flat{{background:#e8eaed;color:#3c4652}} .up{{background:#dcf3e4;color:#14633a}}
.unk{{background:#fff3c4;color:#7a5b00}} .muted{{color:#6b7785}}
.cols{{display:grid;grid-template-columns:1fr 1fr;gap:16px;align-items:start}} .col h2{{margin:4px 0 10px;font-size:17px}}
.card{{background:#fff;border:1px solid #dde1e6;border-left:4px solid #1d4ed8;border-radius:6px;padding:8px 12px;margin:0 0 10px}}
.card.user{{border-left-color:#047857}} .card.final{{border-left-color:#9b1c1c;background:#fffafa}}
.hd{{font-weight:600;margin-bottom:4px}} .arg{{margin:2px 0;white-space:pre-wrap}}
.txt{{white-space:pre-wrap;font-size:13px;max-height:none}} details{{margin:6px 0}}
details>summary{{cursor:pointer;color:#1d4ed8}} details.think>summary{{color:#6d28d9}} details.sys{{margin-bottom:10px}}
details .txt{{background:#fafbfc;border:1px solid #eceff2;border-radius:4px;padding:8px;margin-top:4px}}
mark{{background:#ffe58a}} code{{background:#eef1f4;padding:0 3px;border-radius:3px}}
.note{{font-size:13px;color:#3c4652}}
</style></head><body>
<header><h1>Stay {stay} &middot; window {hm(start)}&ndash;{hm(end)} after ICU admission &middot; Agent A against Agent B (Qwen4)</h1>
<div class="sub">{esc(h.get('age'))}-year-old {'man' if h.get('sex') == 'M' else 'woman'}, {esc(h.get('care_unit'))}, admitted with {esc(h.get('chief_complaint'))}
&middot; official runs (official_v2_qwen4) &middot; MIMIC-III records: local file only, never upload</div></header>
<main>
<div class="box note"><b>Why this window.</b> {esc(NOTES.get((stay, t), ''))}
{esc(cell_text((stay, t), ctx))}</div>

<div class="box"><table class="sum"><tr><th></th><th>Overall</th>{''.join(f'<th>{DOM_NAMES[x]}</th>' for x in DOMAINS)}</tr>{head_rows}</table>
<p class="note">LightGBM probabilities for this half hour: deteriorating {p['det']:.3f} &middot; stable {p['stable']:.3f} &middot; improving {p['imp']:.3f}.
Steps (tool calls incl. Plan and Finish): A {n_a}, B {n_b}. Generated tokens: A {gen(use_a):,}, B {gen(use_b):,}.</p></div>

<div class="box"><b>The Oracle's reference (hindsight; neither arm sees it)</b>
<p>{label(o['patient_status']['label'])} {esc(o['patient_status'].get('rationale'))}</p>
<table class="dom">{oracle_dom}</table>
{f"<details><summary>The Oracle's acute problems ({len(o.get('acute_problems') or [])})</summary><ul>{oracle_probs}</ul></details>" if oracle_probs else ""}</div>

<div class="box"><b>The model's reading as Agent B received it with the handover</b><div class="txt">{md(model['output'])}</div></div>

<div class="cols"><div class="col"><h2>Agent A &mdash; without the reading</h2>{conv_a}</div>
<div class="col"><h2>Agent B &mdash; with the reading</h2>{conv_b}</div></div>
</main></body></html>"""


def main():
    targets = [(_stay(a), int(m)) for a, m in (arg.split(":") for arg in sys.argv[1:])] or DEFAULT
    OUT.mkdir(parents=True, exist_ok=True)
    ctx = context_of_selection()
    for stay, t in targets:
        f = OUT / f"case_{stay}_t{t}_A_vs_B_qwen4.html"
        f.write_text(page(stay, t, ctx), encoding="utf-8")
        print(f)


if __name__ == "__main__":
    main()
