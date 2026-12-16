#!/usr/bin/env python
"""The Status Review console's Oracle check as one HTML file per physician, to send by e-mail. B.Sc.

    python oracle/tools/export_console_html.py oracle/runs/oracle_validation_v3 --operators P01,P02,P03,P04

Since 2026-11-08. The file is the console itself - review_web's index.html, style.css and
app.js, unchanged - plus tools/review_html/shim.js, which answers the page's three server calls in the browser.
Every half hour of the physician's sitting is packed in as the server would send it (Console.case_payload, same
order, same crossover block, same practice patient), gzipped: a patient's record is stored once and each half
hour's "known by its end" is worked out in the page, as label_review_gui.known does. Answers stay in the browser
(localStorage) and leave as one downloaded file, which bin/import_console_answers.py replays through
Console.submit into runs/reviews - the same records a sitting at the server writes.

One file per physician, because the crossover row and the patient order are per physician. Nothing developer-
only is in it (the export refuses --developer): no Oracle label beyond what the view shows, no agent, no model.
The file holds MIMIC-III records: send it only to physicians with PhysioNet credentialing and a signed DUA.
"""
import os
import argparse
import base64
import datetime as _dt
import gzip
import hashlib
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import label_review_gui as console_mod  # noqa: E402

WEB = HERE / "review_web"
SHIM = HERE / "review_html" / "shim.js"
#: what changes as the physician answers: the page asks for it again after every save, so the shim builds it
DYNAMIC = ("navigation", "saved_review", "revision")
FORMAT = "status_review_html_v1"
BAR_CSS = """
#html-answers{position:fixed;left:14px;bottom:14px;z-index:60;display:flex;align-items:center;gap:10px;
  flex-wrap:wrap;max-width:440px;padding:6px 10px;background:var(--card,#fff);border:1px solid var(--line,#d5d9e0);
  border-radius:10px;box-shadow:0 4px 18px rgba(15,23,42,.12);font-size:13px;color:var(--ink,#1f2937)}
#html-answers .ha-count{font-weight:650;font-size:12.5px}
#html-answers .ha-note[hidden]{display:none}
#html-answers .ha-note{flex-basis:100%;font-size:12px;color:var(--muted,#6b7280)}
#html-answers button{font:inherit;font-size:12.5px;font-weight:650;padding:3px 10px;border-radius:7px;cursor:pointer;
  border:1px solid var(--accent,#1d4ed8);background:var(--card,#fff);color:var(--accent,#1d4ed8)}
#html-answers .ha-load{border-color:var(--line,#d5d9e0);color:var(--muted,#6b7280);font-weight:600}
#html-answers.ha-done{border-color:var(--accent,#1d4ed8)}
#html-answers.ha-done button{background:var(--accent,#1d4ed8);color:#fff}
#html-answers .ha-note a{color:var(--accent,#1d4ed8);font-weight:600}
#html-done{border:0;border-radius:16px;padding:28px 30px 22px;max-width:460px;width:calc(100% - 32px);
  box-shadow:0 24px 60px rgba(15,23,42,.30);color:var(--ink,#1f2937);text-align:left}
#html-done::backdrop{background:rgba(15,23,42,.45)}
#html-done .hd-check{width:44px;height:44px;border-radius:50%;display:grid;place-items:center;font-size:24px;
  font-weight:700;color:#fff;background:var(--ok,#067647);margin-bottom:12px}
#html-done h2{margin:0;font-size:20px;font-weight:700}
#html-done .hd-thanks{margin:4px 0 14px;font-size:16px;color:var(--ok,#067647);font-weight:650}
#html-done .hd-steps{margin:0 0 18px;padding-left:20px;font-size:14px;line-height:1.55}
#html-done .hd-steps li{margin:4px 0}
#html-done code{font-size:12px;background:var(--line-2,#f1f5f9);padding:1px 4px;border-radius:4px;word-break:break-all}
#html-done a{color:var(--accent,#1d4ed8);font-weight:600}
#html-done .hd-actions{display:flex;flex-wrap:wrap;gap:8px;align-items:center}
#html-done .hd-actions button,#html-done .hd-mail{font:inherit;font-size:14px;font-weight:650;padding:8px 14px;
  border-radius:9px;cursor:pointer;border:1px solid var(--accent,#1d4ed8);background:#fff;color:var(--accent,#1d4ed8);
  text-decoration:none}
#html-done .hd-dl{background:var(--accent,#1d4ed8)!important;color:#fff!important}
#html-done .hd-close{margin-left:auto;border-color:var(--line,#d5d9e0)!important;color:var(--muted,#6b7280)!important}
#html-done .hd-after{margin:14px 0 0;font-size:12.5px;color:var(--muted,#6b7280)}
#html-done .hd-after[hidden]{display:none}
"""
#: where the answers file goes back (2026-11-09); --return-to overrides it, an empty value leaves the address out
RETURN_TO = os.environ.get("CONSOLE_RETURN_TO", "")


def console_for(setdir: Path, operator: str, view: str, out: Path, time_critical=False, controls=False, blind=False):
    """The console a physician would get at the server (no --developer, saving on)."""
    args = argparse.Namespace(operator=operator, rundir=setdir, only=None, out=out, mode="independent",
                              windows="all", developer=False, ml_predictions=None, agent_dir=None,
                              ask_problems=False, validation=False, oracle_validation=setdir, view=view,
                              time_critical=time_critical, controls=controls, blind=blind, study=None, arm=None,
                              inspect=False, port=0, no_browser=True)
    return console_mod.Console(setdir, args)


def bundle_for(console, return_to: str = RETURN_TO) -> dict:
    values, index_of = [], {}

    def ref(value):
        text = json.dumps(value, ensure_ascii=False)
        key = hashlib.sha256(text.encode()).hexdigest()
        if key not in index_of:
            index_of[key] = len(values)
            values.append(value)
        return index_of[key]

    patients = list(dict.fromkeys(a for a, _ in console.queue))
    check_order = console.ov_check_order
    console.ov_check_order = lambda index: None          # every half hour, not only the first open one
    try:
        cases, keys = [], []
        for index in range(len(console.queue)):
            payload = console.case_payload(index)
            for k in DYNAMIC:
                payload.pop(k, None)
            payload["records"] = [{k: v for k, v in r.items() if k != "known"} for r in payload["records"]]
            if "sitting_info" in payload:
                for segment, alias in zip(payload["sitting_info"]["sitting"], patients):
                    segment["alias_key"] = alias
            cases.append({k: ref(v) for k, v in payload.items()})
            keys += [k for k in payload if k not in keys]
    finally:
        console.ov_check_order = check_order
        console.started.clear()
    session = console_mod.session_payload(console)
    session.pop("navigation")
    return {
        "format": FORMAT, "set": console.ov["name"], "operator": console.args.operator,
        "run_id": console.run_id, "view": console.view, "time_critical": console.time_critical,
        "controls": bool(console.controls), "blind": bool(getattr(console, "blind_info", None)),
        "built_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "queue": [list(k) for k in console.queue],
        "navigation": console.navigation(),
        "session": ref(session), "case_keys": keys, "cases": cases, "values": values,
        "return_to": return_to or "",
    }


def html_for(bundle: dict) -> str:
    packed = base64.b64encode(gzip.compress(json.dumps(bundle, ensure_ascii=False,
                                                       separators=(",", ":")).encode(), 9)).decode()
    page = (WEB / "index.html").read_text(encoding="utf-8")
    css = (WEB / "style.css").read_text(encoding="utf-8") + BAR_CSS
    app = (WEB / "app.js").read_text(encoding="utf-8")
    shim = SHIM.read_text(encoding="utf-8")
    for needle in ('<link rel="stylesheet" href="/style.css">', '<script src="/app.js" defer></script>'):
        if needle not in page:
            raise SystemExit(f"index.html changed: {needle} not found")
    guard = lambda text: text.replace("</script", "<\\/script")
    page = page.replace('<link rel="stylesheet" href="/style.css">', f"<style>\n{css}\n</style>")
    page = page.replace('<script src="/app.js" defer></script>', "")
    page = page.replace(f"<title>Status Review</title>",
                        f"<title>Status Review · {bundle['operator']}</title>")
    tail = (f'<script type="application/octet-stream" id="review-bundle">{packed}</script>\n'
            f"<script>\n{guard(shim)}\n</script>\n<script>\n{guard(app)}\n</script>\n")
    if "</body>" not in page:
        raise SystemExit("index.html has no </body>")
    return page.replace("</body>", tail + "</body>")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("set", type=Path, help="an Oracle-check set, runs/<name>")
    p.add_argument("--operators", required=True, help="comma-separated physician ids (one file each)")
    p.add_argument("--view", default="suggestion", choices=("suggestion", "crossover", "raw", "evidence"),
                   help="since 2026-11-09 always the suggestion (6 patients, no crossover); crossover as before")
    p.add_argument("--blind", action="store_true",
                   help="with --view suggestion: the half hours of the set's blind.json come without a suggestion")
    p.add_argument("--out", type=Path, default=None, help="folder for the files (default: <set>/html)")
    p.add_argument("--return-to", default=RETURN_TO,
                   help=f"e-mail address the 'all done' window names for the answers file (default {RETURN_TO}; '' for none)")
    a = p.parse_args()
    setdir = a.set.resolve()
    out = (a.out or setdir / "html").resolve()
    out.mkdir(parents=True, exist_ok=True)
    if a.blind and not (setdir / "blind.json").exists():
        raise SystemExit(f"{setdir.name} has no blind.json; draw it with bin/draw_blind_windows.py first")
    for operator in a.operators.split(","):
        with tempfile.TemporaryDirectory() as tmp:       # no review file is read or written here
            console = console_for(setdir, operator, a.view, Path(tmp), blind=a.blind)
            bundle = bundle_for(console, a.return_to)
        target = out / f"StatusReview_{bundle['set']}_{operator}.html"
        target.write_text(html_for(bundle), encoding="utf-8")
        print(f"{operator}: {target}  {target.stat().st_size / 1e6:.1f} MB, {len(bundle['queue'])} half hours, "
              f"run {bundle['run_id']}" + (f", {len(console.blind)} without a suggestion" if a.blind else ""))


if __name__ == "__main__":
    main()
