#!/usr/bin/env python
"""Appendix H, second page: the commands tools/vllm_session.sh sends to the IU GPU instance, as an English page.

    python agent/tools/vllm_settings_page.py OUT_DIR       # -> OUT_DIR/vllm_settings.html (screenshot it)

A dry run (DRY_RUN=1): nothing is sent, no instance is started. The key is masked by the script itself, the host is
the placeholder student@IU-VM. Replaces the German page of 2026-11-19 (2026-12-01).
The model is the session script's profile (VLLM_PROFILE, default qwen4; 2026-12-07), read through its describe step.
"""
import html
import os
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

AGENT = Path(__file__).resolve().parents[1]
out = Path(sys.argv[1]) if len(sys.argv) > 1 else AGENT / "runs_settings_page"
out.mkdir(parents=True, exist_ok=True)
dry_env = {**os.environ, "DRY_RUN": "1", "VLLM_API_KEY": "placeholder-not-sent", "HF_TOKEN": "placeholder-not-sent"}
dry = subprocess.run(["bash", "tools/vllm_session.sh", "start", "student@IU-VM"], cwd=AGENT, capture_output=True,
                     text=True, env=dry_env, timeout=60)
if dry.returncode != 0:
    sys.exit(dry.stderr or dry.stdout)
text = re.sub(r"-S \S*/(vllm-tunnel\.sock)", r"-S \1", dry.stdout.strip())     # local socket path: name only
code = html.escape(text)
for mark in ("--host 127.0.0.1 --port 8000", "-L 8000:127.0.0.1:8000"):
    code = code.replace(html.escape(mark), f"<mark>{html.escape(mark)}</mark>")
stamp = datetime.now().astimezone().strftime("%-d %B %Y, %H:%M")
# The pins the setup step installs and the start step serves: the profile's line of tools/vllm_session.sh describe.
described = subprocess.run(["bash", "tools/vllm_session.sh", "describe"], cwd=AGENT, capture_output=True, text=True,
                           env=dry_env, timeout=60).stdout.splitlines()[0]
pins = dict(part.split("=", 1) for part in described.split())
model, revision, version = pins["model"].split("/")[-1], pins["revision"], pins["vllm"]
page = f"""<!doctype html><html lang=en><meta charset=utf-8><title>The agents on the IU GPU instance: data protection settings</title>
<style>
body {{ font-family: -apple-system, "Segoe UI", Helvetica, Arial, sans-serif; background: #eef0f3; margin: 0; padding: 28px 36px; color: #1f2328; }}
h1 {{ font-size: 21px; margin: 0 0 4px; }} .sub {{ color: #57606a; font-size: 13.5px; margin: 0 0 18px; }}
section {{ background: #fff; border: 1px solid #d0d7de; border-radius: 8px; overflow: hidden; }}
h2 {{ font-size: 15px; margin: 0; padding: 10px 14px; border-bottom: 1px solid #d0d7de; background: #f6f8fa; }}
pre {{ margin: 0; padding: 12px 14px; background: #161b22; color: #e6edf3; font-size: 12.5px; white-space: pre-wrap;
       word-break: break-all; font-family: "SFMono-Regular", Consolas, "Liberation Mono", monospace; }}
mark {{ background: #9e6a03; color: #fff; padding: 0 2px; }}
section p {{ margin: 0; padding: 10px 14px; font-size: 13.5px; line-height: 1.5; }} b.ok {{ color: #1a7f37; }}
</style>
<h1>Data protection settings: the agents on the IU GPU instance</h1>
<p class=sub>The commands that tools/vllm_session.sh sends to the instance at start-up (dry run on {stamp}; key and
host name replaced). Model: {model} at revision {revision[:12]}, served with vLLM {version} on the IU instance
(RTX PRO 6000).</p>
<section><h2>What runs on the instance</h2>
<pre>{code}</pre>
<p>Only the language model runs on the instance (vLLM, weights from Hugging Face). The MIMIC database and the agent's
tools stay on the author's computer. The instance sees only the text of the request being answered, including the
excerpts the agent has just read, and holds it in memory while it answers. <b class=ok>--host 127.0.0.1</b>: the server
can be reached only from the instance itself, not from the network. <b class=ok>-L 8000:127.0.0.1:8000</b>: the
author's computer reaches it through an encrypted SSH tunnel, and the server also requires a key. No option for
logging requests (--enable-log-requests) is set. The prefix cache (--enable-prefix-caching) lives only in GPU memory
and is gone when vLLM stops; after the run, the instance is stopped in the IU portal.</p></section>
</html>"""
(out / "vllm_settings.html").write_text(page)
print(out / "vllm_settings.html")
