"""Did Gemini 4 Hydrogen get the same input as the Oracle (Gemini 3.8 Flash) on the first 100 test patients?
Recomputes every hash from the files; prints aggregates only.

  python3 oracle/bin/check_second_model_inputs.py
  python3 oracle/bin/check_second_model_inputs.py runs/second_model_hydrogen_test_all299   # 2026-12-14: another folder, same checks
"""
import json, hashlib, collections, statistics as st, sys
from pathlib import Path
G = Path(__file__).resolve().parents[1]
H = G / (sys.argv[1] if len(sys.argv) > 1 else "runs/second_model_hydrogen_test_first100_all")
O = G / "runs/official_v2_test_agent"
sha = lambda b: hashlib.sha256(b).hexdigest()
J = lambda p: json.loads(Path(p).read_text())

rows, problems = [], []
for d in sorted(p for p in H.iterdir() if p.is_dir() or p.is_symlink()):
    alias, real = d.name, d.resolve()
    o = O / alias
    r = dict(alias=alias, source=real.parent.name)
    hj = sorted((real / "job").iterdir()); oj = sorted((o / "job").iterdir())
    r["h_jobs"], r["o_jobs"] = len(hj), len(oj)
    hp = (hj[0] / "prompt.txt").read_bytes(); op = (oj[0] / "prompt.txt").read_bytes()
    r["prompt_equal"] = hp == op
    r["prompt_chars"] = len(hp.decode("utf-8"))
    r["prompt_sha"] = sha(hp)
    ot = J(oj[0] / "transport.json"); bt = J(hj[0] / "batch_transport.json")
    r["sent_hash_equal"] = ot.get("prompt_sha256") == sha(hp.decode("utf-8").encode())   # what the Oracle's call recorded as sent
    r["top_prompt_equal"] = (o / "prompt.txt").read_bytes() == op if (o / "prompt.txt").exists() else None
    r["payload_equal"] = (real / "payload.json").read_bytes() == (o / "payload.json").read_bytes()
    r["schema_file_sha"] = sha((hj[0] / "schema.json").read_bytes()) if (hj[0] / "schema.json").exists() else None
    ha, oa = J(real / "annotation_run.json"), J(o / "annotation_run.json")
    r["schema_equal"] = ha.get("schema_sha256") == oa.get("schema_sha256")
    r["instructions_equal"] = ha["prompt_provenance"]["instructions_sha256"] == oa["prompt_provenance"]["instructions_sha256"]
    r["prompt_version"] = (ha["prompt_provenance"]["prompt_version"], oa["prompt_provenance"]["prompt_version"])
    r["payload_version"] = (ha.get("payload_version"), oa.get("payload_version"))
    r["windows_equal"] = ha["transport"]["window_ids"] == oa["transport"]["window_ids"]
    r["n_windows"] = len(ha["transport"]["window_ids"])
    r["h_status"], r["o_status"] = ha.get("status"), oa.get("status")
    r["h_errors"], r["h_repairs"] = len(ha.get("errors") or []), len(ha.get("repairs") or [])
    r["o_repairs"] = len(oa.get("repairs") or [])
    r["h_tries"] = len(list(hj[0].glob("result_try*.json")))
    r["o_attempts"] = len(ot.get("attempts") or [])
    r["h_model"], r["o_model"] = bt.get("model_served"), ot.get("model_served")
    r["h_finish"], r["o_finish"] = bt.get("finish_reason"), ot.get("finish_reason")
    r["h_row_status"] = bt.get("status")
    r["h_effort"], r["o_effort"] = bt.get("reasoning_effort"), ot.get("reasoning_effort")
    r["h_seed"], r["o_seed"] = bt.get("seed"), ot.get("seed")
    r["h_in"], r["o_in"] = bt["usage"]["input_tokens"], ot["usage"]["input_tokens"]
    r["h_reason"], r["o_reason"] = bt["usage"]["reasoning_tokens"], ot["usage"]["reasoning_tokens"]
    r["h_out"], r["o_out"] = bt["usage"]["output_tokens"], ot["usage"]["output_tokens"]
    r["h_cached"] = bt["usage"].get("cached_input_tokens")
    r["h_thought_chars"], r["o_thought_chars"] = bt.get("reasoning_characters"), ot.get("reasoning_characters")
    # the answers: same windows labelled, labels within the label space
    hw = {w["window_id"]: w for w in J(real / "annotation.json").get("windows", [])} if isinstance(J(real / "annotation.json"), dict) else {}
    ow = {w["window_id"]: w for w in J(o / "annotation.json").get("windows", [])} if isinstance(J(o / "annotation.json"), dict) else {}
    r["answer_windows_equal"] = sorted(hw) == sorted(ow) == sorted(ha["transport"]["window_ids"])
    r["h_labels"] = [w.get("patient_status", {}).get("label") for w in hw.values()]
    r["h_citations"], r["o_citations"] = ha.get("citations"), oa.get("citations")
    rows.append(r)

n = len(rows)
print(f"patients checked: {n}; Hydrogen folders from: {dict(collections.Counter(r['source'] for r in rows))}")
def allof(key, want=True):
    bad = [r["alias"] for r in rows if r[key] != want]
    print(f"  {key:22s}: {n - len(bad)}/{n}" + (f"  NOT: {bad[:8]}" if bad else ""))
for k in ("prompt_equal", "sent_hash_equal", "top_prompt_equal", "payload_equal", "schema_equal", "instructions_equal",
          "windows_equal", "answer_windows_equal"):
    allof(k)
for k in ("h_jobs", "o_jobs", "n_windows", "prompt_version", "payload_version", "schema_file_sha", "h_status", "o_status", "h_errors",
          "h_repairs", "o_repairs", "h_tries", "o_attempts", "h_model", "o_model", "h_finish", "o_finish", "h_row_status",
          "h_effort", "o_effort", "h_seed", "o_seed", "h_cached"):
    c = collections.Counter(str(r[k])[:70] for r in rows)
    print(f"  {k:22s}: {dict(c)}")
ratio = [r["h_in"] / r["o_in"] for r in rows]
print(f"  input tokens Hydrogen / Oracle per request: min {min(ratio):.4f}, median {st.median(ratio):.4f}, max {max(ratio):.4f}")
print(f"  input tokens: Hydrogen sum {sum(r['h_in'] for r in rows):,} (median {int(st.median(r['h_in'] for r in rows)):,}, max {max(r['h_in'] for r in rows):,}); "
      f"Oracle sum {sum(r['o_in'] for r in rows):,} (max {max(r['o_in'] for r in rows):,})")
print(f"  prompt characters: median {int(st.median(r['prompt_chars'] for r in rows)):,}, max {max(r['prompt_chars'] for r in rows):,}")
for k in ("h_reason", "o_reason", "h_out", "o_out", "h_thought_chars", "o_thought_chars", "h_citations", "o_citations"):
    v = [r[k] or 0 for r in rows]
    print(f"  {k:22s}: min {min(v):,}, median {int(st.median(v)):,}, max {max(v):,}, zero in {sum(x == 0 for x in v)}")
labs = collections.Counter(l for r in rows for l in r["h_labels"])
print(f"  Hydrogen labels: {dict(labs)} (windows {sum(labs.values())})")
worst = sorted(rows, key=lambda r: abs(r["h_in"] / r["o_in"] - 1), reverse=True)[:3]
print("  largest token deviations:", [(r["alias"], r["h_in"], r["o_in"]) for r in worst])
