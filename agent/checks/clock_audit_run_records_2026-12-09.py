"""Clock audit of the official agent run records, counts only (2026-12-09; a check script, not part of the frozen code).

    agent/.venv-wfdb/bin/python agent/checks/clock_audit_run_records_2026-12-09.py [folder ...]

Default folders under agent/src/raw/evaluable_outputs: official_v2_qwen4, official_v2_qwen4_repeat,
official_v2_medgemma2. Reads per run record only metadata (arm, cutoff, clock settings, tools offered, prompt version,
model) and the `boundary` block that run_mimic.py writes from StayClock.audit(). Never reads `status`, `conversation`
or `tool_log`; the DeteriorationModel read is taken from the clock's own access list. Recounts the audit
independently: in status mode grace and result horizon are 0, so no admitted access may carry an offset or a store
offset past the cutoff. Prints counts only, no ids, no values, no labels.
"""
import json
import sys
from collections import Counter
from pathlib import Path

BASE = Path(__file__).resolve().parents[2] / "agent/src/raw/evaluable_outputs"
folders = sys.argv[1:] or ["official_v2_qwen4", "official_v2_qwen4_repeat", "official_v2_medgemma2"]

for name in folders:
    d = BASE / name
    files = sorted(d.glob("case_*.json"))
    t = Counter()
    rules, modes, tools, versions = Counter(), Counter(), Counter(), Counter()
    for f in files:
        try:
            r = json.loads(f.read_text())
        except Exception:  # noqa: BLE001 - a record being written right now
            t["unreadable"] += 1
            continue
        m, b = r["metadata"], r["boundary"]
        arm = m.get("arm")
        cut = int(m["prediction_time_minutes"])
        t[f"runs_arm{arm}"] += 1
        t["runs"] += 1
        t["violations_recorded"] += len(b["violations"])
        t["runs_with_violation"] += bool(b["violations"])
        t["late_entries_recorded"] += len(b["late_entry_accesses"])
        t["runs_with_late_entry"] += bool(b["late_entry_accesses"])
        t["accesses"] += len(b["accesses"])
        t["n_accesses_mismatch"] += b["n_accesses"] != len(b["accesses"])
        # independent recount: status mode has grace 0 and result horizon 0, so every bound is the cutoff
        live = [a for a in b["accesses"] if a["kind"] != "denied"]
        t["denied_accesses"] += len(b["accesses"]) - len(live)
        t["recount_offset_past_cutoff"] += sum(a["offset_minutes"] is not None and a["offset_minutes"] > cut for a in live)
        t["recount_store_past_cutoff"] += sum(a["store_offset_minutes"] is not None and a["store_offset_minutes"] > cut
                                              for a in live)
        mx = b.get("max_offset_served")
        t["max_offset_served_past_cutoff"] += mx is not None and mx > cut
        t["grace_or_horizon_not_0"] += bool(m.get("assessment_grace_minutes")) or bool(m.get("result_horizon_minutes"))
        t["storetime_not_enforced"] += m.get("enforce_storetime") is not True
        rules[m.get("availability_rule")] += 1
        modes[m.get("boundary_mode")] += 1
        versions[((m.get("status_prompt_provenance") or {}).get("status_prompt_version"), m.get("model"))] += 1
        tools[(arm, tuple(m.get("tools_offered") or []))] += 1
        dm = [a for a in b["accesses"] if a["tool"] == "DeteriorationModel"]
        if arm == "B":
            t["armB_model_read_once"] += len(dm) == 1
            t["armB_model_read_at_edge"] += len(dm) == 1 and dm[0]["offset_minutes"] == cut
            t["armB_model_denied"] += any(a["kind"] == "denied" for a in dm)
        else:
            t["armA_model_reads"] += len(dm)
    print(f"== {name}: {len(files)} record files")
    for k in sorted(t):
        print(f"  {k:34s} {t[k]}")
    print(f"  availability rules: {len(rules)} distinct; p50 in text: "
          f"{sum(v for k, v in rules.items() if k and 'p50' in k)}, p90 in text: {sum(v for k, v in rules.items() if k and 'p90' in k)}")
    print(f"  boundary modes: {dict(modes)}")
    for (version, model), n in versions.items():
        print(f"  prompt {version}, model {model}: {n} runs")
    for (arm, offered), n in sorted(tools.items(), key=lambda x: (str(x[0][0]), -x[1])):
        print(f"  arm {arm} offered ({n} runs): {', '.join(offered)}")
