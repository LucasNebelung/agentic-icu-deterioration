#!/usr/bin/env python3
"""The post hoc scripts that rest on Agent B, run on the call-rule rerun (study protocol, rows of 2026-12-18,
"call-rule rerun"): Agent A is the official arm A, Agent B is the rerun's arm S (arm B as designed, with the sentence
on the call rule).

    # stand-in check, before any record of the rerun is opened: the official arm-B records stand in for arm S; every
    # output must equal the stored output of the script
    agent/.venv-wfdb/bin/python results/posthoc_callrule_dependents.py --stand-in

    # the real run, after the last planned run of both LLMs and after results/posthoc_callrule_analysis.py
    agent/.venv-wfdb/bin/python results/posthoc_callrule_dependents.py --after-last-run

    # dress rehearsal of the whole chain, never a result: arm R of the ablation (ablation_v1, unsealed since
    # 2026-12-14) stands in for arm S; the output folder must lie outside the repository
    agent/.venv-wfdb/bin/python results/posthoc_callrule_dependents.py --rehearsal --out-root DIR

No committed script is edited. Each script is run from its source file with a short list of replacements; every
replacement must match exactly once and is printed. What is replaced:
  - the output folder: results/output/posthoc_callrule_dependents/<script> (stand-in: ..._standin/<script>);
  - the main folder of each LLM as the frozen loader returns it: merged_main() of results/posthoc_callrule_analysis.py
    (official arm A, arm S keyed as B), so every number on Agent B rests on the one merge of the main analysis; the
    repeat and p90 folders stay the official ones;
  - the case files and traces that a script reads by name: a view folder OUTSIDE the repository that holds symbolic
    links only (no record is copied): the official arm-A files under their names, the arm-S files under the names of
    arm B. metadata.arm "S" is read as "B" in memory, and only for the scripts' own reads, never inside the frozen
    loader. Before the scripts run, the view is compared with merged_main(), window by window and arm by arm;
  - the official analysis a script checks itself against: results/output/posthoc_callrule/analysis.json.
Checks of the scripts that do not apply to the rerun and are switched off for it (not in the stand-in):
  - posthoc_by_call.py, check 2: the draft of 2026-12-10 (official runs) is not compared;
  - posthoc_tool_use.py: the hard-coded number of official arm-B runs whose first call is Plan (45, 2).
One change of substance, posthoc_llm_effort.py, GPU time (not in the stand-in): the script assumes one session without
a pause that holds both arms. Here the GPU hours of Agent A come from the official session as before (asserted equal
to the stored official output), those of Agent B from the rerun's session; a session's time is the union of its run
intervals, so pauses between stages do not count, and it is divided among the runs by their duration as before.

Scripts (in this order): posthoc_planning_check, posthoc_tool_use, posthoc_by_call, posthoc_arms_second_model (with the
arguments of the run on all 299 patients of 2026-12-14), posthoc_llm_head_to_head, posthoc_llm_difference,
posthoc_two_llm_intervals, posthoc_llm_profile, posthoc_llm_effort, posthoc_v23_numbers.
Not here, because they stay on the official runs: posthoc_ablation (v1, v2), posthoc_call_rule, posthoc_case_traces,
posthoc_lgbm_second_model; the repeat and the p90 run.

Blind rule: --after-last-run refuses until both rerun folders are complete (rerun_complete() of
results/posthoc_callrule_analysis.py, file names only).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results"
RAW = REPO / "agent/src/raw"
LLMS = ("qwen4", "medgemma2")
OFFICIAL = {k: f"official_v2_{k}" for k in LLMS}
# the folders whose arm stands for Agent B, and that arm's letter
SOURCE = {"stand-in": (OFFICIAL, "B"),
          "after-last-run": ({k: f"callrule_v1_{k}" for k in LLMS}, "S"),
          "rehearsal": ({k: f"ablation_v1_{k}" for k in LLMS}, "R")}
STEPS = ("posthoc_planning_check", "posthoc_tool_use", "posthoc_by_call", "posthoc_arms_second_model",
         "posthoc_llm_head_to_head", "posthoc_llm_difference", "posthoc_two_llm_intervals", "posthoc_llm_profile",
         "posthoc_llm_effort", "posthoc_v23_numbers")
# the stored output each script's stand-in output must equal
STORED = {s: s for s in STEPS} | {"posthoc_arms_second_model": "posthoc_arms_second_model_299"}
ANALYSIS_REF = 'REPO / "results/output/official_analysis/analysis.json"'


def config(mode, out_root):
    if mode == "rehearsal":
        root = Path(out_root).resolve()
        if REPO in root.parents or root == REPO:
            raise SystemExit("REFUSED: the rehearsal writes outside the repository only")
        return {"mode": mode, "out": root, "analysis": root / "posthoc_callrule", "view": root / "view"}
    name = "posthoc_callrule_dependents" + ("_standin" if mode == "stand-in" else "")
    return {"mode": mode, "out": REPO / "results/output" / name,
            "analysis": REPO / "results/output" / ("official_analysis" if mode == "stand-in" else "posthoc_callrule"),
            "view": Path.home() / "bsc_callrule_view" / mode}


# ---------------------------------------------------------------------------------------------------- the view folder
def build_view(cfg):
    """Symbolic links only. evaluable_outputs/official_v2_<llm>/ and traces_official_v2_<llm>/ as the scripts expect
    them: arm A from the official folder, arm B from the source folder of the mode (its arm under the name of arm B)."""
    view, (source, arm) = cfg["view"], SOURCE[cfg["mode"]]
    if view.exists():
        for p in view.rglob("*"):
            if not p.is_dir() and not p.is_symlink():
                raise SystemExit(f"REFUSED: {p} in the view folder is not a symbolic link; nothing was removed")
        for p in sorted(view.rglob("*"), reverse=True):
            p.unlink() if p.is_symlink() else p.rmdir()
    counts = {}
    for k in LLMS:
        for kind, src_a, src_b, ext in (
                ("evaluable_outputs/" + OFFICIAL[k], RAW / "evaluable_outputs" / OFFICIAL[k], RAW / "evaluable_outputs" / source[k], ".json"),
                ("traces_" + OFFICIAL[k], RAW / ("traces_" + OFFICIAL[k]), RAW / ("traces_" + source[k]), ".jsonl")):
            dst = view / kind
            dst.mkdir(parents=True)
            a = sorted(src_a.glob("case_*_status_none" + ext))
            b = sorted(src_b.glob(f"case_*_status_none_arm{arm}{ext}"))
            for p in a:
                (dst / p.name).symlink_to(p)
            for p in b:
                (dst / p.name.replace(f"_arm{arm}{ext}", f"_armB{ext}")).symlink_to(p)
            counts[f"{k} {kind.split('/')[0].split('_')[0]}"] = (len(a), len(b))
    print(f"view {view}: links per LLM (arm A, arm {arm} as B): {counts}", flush=True)


# ------------------------------------------------------------------------------- the child: one script, one process
def setup(cfg):
    """The frozen loader with the merged main folders, and the in-memory reading of the rerun's arm as B."""
    sys.path.insert(0, str(RESULTS))
    import posthoc_callrule_analysis as CR          # checks the sha256 of the frozen script on import
    OA, original = CR.OA, CR._load
    mode, (source, arm) = cfg["mode"], SOURCE[cfg["mode"]]
    state = {"relabel": mode != "stand-in"}
    plain_loads = json.loads

    def loads(s, *a, **kw):
        d = plain_loads(s, *a, **kw)
        if state["relabel"] and isinstance(d, dict) and isinstance(d.get("metadata"), dict) and d["metadata"].get("arm") == arm:
            d["metadata"]["arm"] = "B"
        return d

    json.loads = loads                              # json.load calls it too
    cache = {}

    def as_they_are(load, *a):
        """A call of the frozen loader: it reads the records as they are, arm S as S."""
        was, state["relabel"] = state["relabel"], False
        try:
            return load(*a)
        finally:
            state["relabel"] = was

    def merged(k):
        if k not in cache:
            if mode == "rehearsal":
                cache[k] = CR.merged(as_they_are(original, OA.OUTPUTS / OFFICIAL[k], "main", True),
                                     as_they_are(original, OA.OUTPUTS / source[k], "main", True), arm,
                                     f"REHEARSAL {OFFICIAL[k]} (arm A) + {source[k]} (arm {arm} as B)")
            else:
                cache[k] = as_they_are(CR.merged_main, k, mode == "after-last-run")
        return cache[k]

    def loader(path, role, unseal):
        name = Path(path).name
        for k in LLMS:
            if role == "main" and name in (OFFICIAL[k], source[k]):
                return merged(k)
        return as_they_are(original, path, role, unseal)

    OA.load_agent_folder = loader
    return CR, OA, merged


def sessions(cfg, k):
    """Per arm, the session its runs ran in: wall seconds (the union of the run intervals, so pauses do not count),
    the summed run seconds, the number of runs and of pauses. Arm A: the official session, all its runs. Arm B: the
    session of the mode's source folder, all its runs."""
    def facts(folder):
        span, total = [], 0.0
        for p in sorted(folder.glob("case_*.jsonl")):
            lines = p.read_text().splitlines()
            a, b = (datetime.fromisoformat(json.loads(lines[i])["ts"]) for i in (0, -1))
            span.append((a, b))
            total += (b - a).total_seconds()
        span.sort()
        wall, pauses, (start, end) = 0.0, 0, span[0]
        for a, b in span[1:]:
            if a > end:
                wall, pauses, start, end = wall + (end - start).total_seconds(), pauses + 1, a, b
            else:
                end = max(end, b)
        return {"wall": wall + (end - start).total_seconds(), "total": total, "runs": len(span), "pauses": pauses}
    out = {"A": facts(RAW / ("traces_" + OFFICIAL[k])), "B": facts(RAW / ("traces_" + SOURCE[cfg["mode"]][0][k]))}
    stored = json.loads((REPO / "results/output/posthoc_llm_effort/result.json").read_text())["gpu"][k]
    assert out["A"]["pauses"] == 0 and abs(out["A"]["wall"] / 3600 - stored["session_hours"]) < 1e-9, \
        f"{k}: the official session's time differs from the stored output"
    assert abs(out["A"]["total"] / out["A"]["wall"] - stored["runs_in_parallel"]) < 1e-9
    return out


def replacements(step, cfg):
    """(old, new) pairs for the source of one script; each must match exactly once."""
    P = lambda p: f"Path({str(p)!r})"
    out, view, real = cfg["out"] / step, cfg["view"], cfg["mode"] != "stand-in"
    r = [(f'OUT = REPO / "results/output/{step}"', f"OUT = {P(out)}")] if step != "posthoc_arms_second_model" else []
    if step in ("posthoc_by_call", "posthoc_llm_head_to_head", "posthoc_llm_difference", "posthoc_two_llm_intervals"):
        r.append((ANALYSIS_REF, P(cfg["analysis"] / "analysis.json")))
    if step in ("posthoc_by_call", "posthoc_tool_use"):
        r.append(('ROOT = REPO / "agent/src/raw/evaluable_outputs"', f'ROOT = {P(view / "evaluable_outputs")}'))
    if step == "posthoc_by_call" and real:
        r.append(('DRAFT = REPO / "results/output/draft_fig09/by_call_numbers.json"',
                  'DRAFT = REPO / "results/output/draft_fig09/does_not_apply_to_the_rerun.json"'))
    if step == "posthoc_tool_use" and real:
        r.append(("assert first_plan.get(1, 0) == PLAN_FIRST[(llm, arm)]",
                  'assert arm == "B" or first_plan.get(1, 0) == PLAN_FIRST[(llm, arm)]'))
    if step == "posthoc_planning_check":
        r.append(('RAW = REPO / "agent/src/raw"', f"RAW = {P(view)}"))
    if step == "posthoc_llm_profile":
        r += [('d = json.loads((OA.OUTPUTS / folder / f"case_', f'd = json.loads(({P(view / "evaluable_outputs")} / folder / f"case_'),
              ('REPO / "results/output/posthoc_llm_head_to_head/result.json"', P(cfg["out"] / "posthoc_llm_head_to_head/result.json"))]
    if step == "posthoc_v23_numbers":
        r.append(('f = OA.OUTPUTS / folder / f"case_',
                  f'f = ({P(view / "evaluable_outputs")} if folder in FOLDERS.values() else OA.OUTPUTS) / folder / f"case_'))
    if step == "posthoc_llm_effort":
        r += [('(OA.OUTPUTS / f / f"{name(s, t, a)}.json")', f'({P(view / "evaluable_outputs")} / f / f"{{name(s, t, a)}}.json")'),
              ('traces = OA.OUTPUTS.parent / f"traces_{f}"', f'traces = {P(view)} / f"traces_{{f}}"')]
        if real:
            r += [('''    span.sort()
    end = span[0][1]
    for a, b in span[1:]:
        assert a <= end, "the session has a gap"
        end = max(end, b)
    wall = (end - span[0][0]).total_seconds()
    res["gpu"][k] = {"session_hours": wall / 3600, "runs_in_parallel": sum(dur.values()) / wall}
''', '''    SESS = CALLRULE_SESSIONS(k)
    res["gpu"][k] = {"session_hours": SESS["A"]["wall"] / 3600, "runs_in_parallel": SESS["A"]["total"] / SESS["A"]["wall"]}
    res["gpu"][k + "_rerun"] = {"session_hours": SESS["B"]["wall"] / 3600, "runs_in_parallel": SESS["B"]["total"] / SESS["B"]["wall"],
                               "runs": SESS["B"]["runs"], "pauses": SESS["B"]["pauses"]}
'''),
                  ('"gpu_hours": wall * sum(dur[i] for i in ids) / sum(dur.values()) / 3600}',
                   '"gpu_hours": SESS[a]["wall"] * sum(dur[i] for i in ids) / SESS[a]["total"] / 3600}')]
    return r


def arguments(step, cfg):
    if step != "posthoc_arms_second_model":
        return []
    rel = lambda p: os.path.relpath(p, REPO) if REPO in Path(p).parents else str(p)
    return ["--hydrogen", "oracle/runs/second_model_hydrogen_test_all299", "--oracle-set", "oracle/runs/official_v2_test_agent",
            "--official", rel(cfg["analysis"]), "--lgbm-summary", "results/output/posthoc_lgbm_second_model_299/summary.txt",
            "--out", rel(cfg["out"] / step)]


def run_one(step, cfg):
    setup(cfg)
    path = RESULTS / f"{step}.py"
    src = path.read_text()
    for old, new in replacements(step, cfg):
        if src.count(old) != 1:
            raise SystemExit(f"CHECK FAILED: {step}: {src.count(old)} matches of {old!r}")
        src = src.replace(old, new)
        print(f"  replaced in {step}.py: {old.strip().splitlines()[0][:110]!r} -> {new.strip().splitlines()[0][:150]!r}")
    sys.argv = [str(path)] + arguments(step, cfg)
    print(f"  arguments: {' '.join(sys.argv[1:]) or '(none)'}", flush=True)
    scope = {"__name__": "__main__", "__file__": str(path), "CALLRULE_SESSIONS": lambda k: sessions(cfg, k)}
    exec(compile(src, str(path), "exec"), scope)


def run_analysis(cfg):
    """Rehearsal only: the frozen analysis on the rehearsal's merge, with the arguments of the real run (main folders
    only). The real analysis is results/posthoc_callrule_analysis.py --after-last-run."""
    CR, OA, _ = setup(cfg)
    source = SOURCE["rehearsal"][0]
    OA.main(CR.OFFICIAL_RUN + [x for k in LLMS for x in ("--run", f"{k}:main={source[k]}")] + ["--out", str(cfg["analysis"])])


def check_view(cfg):
    """The view against the merged main folders: every run of both arms, the answer's label as the scripts read it."""
    CR, OA, merged = setup(cfg)
    for k in LLMS:
        m, n, differ = merged(k), 0, []
        for (s, t, a), run in m["runs"].items():
            f = cfg["view"] / "evaluable_outputs" / OFFICIAL[k] / f"case_{s}_realistic_t{t}_status_none{'' if a == 'A' else '_armB'}.json"
            d = json.loads(f.read_text())
            try:
                label = d["status"]["student"]["patient_status"]["label"]
            except (KeyError, TypeError):
                label = None
            n += 1
            if (d["metadata"].get("arm") or "A") != a or (run["answered"] and label != run["label"]):
                differ.append((s, t, a))
        files = len(list((cfg["view"] / "evaluable_outputs" / OFFICIAL[k]).glob("case_*.json")))
        print(f"view check {k}: {m['name']}: {m['cases']}; {n} runs compared with the view ({files} files), {len(differ)} differ", flush=True)
        if differ or files != n:
            raise SystemExit(f"CHECK FAILED: the view differs from the merged main folder of {k}: {differ[:5]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--stand-in", action="store_const", dest="mode", const="stand-in")
    mode.add_argument("--after-last-run", action="store_const", dest="mode", const="after-last-run")
    mode.add_argument("--rehearsal", action="store_const", dest="mode", const="rehearsal")
    ap.add_argument("--out-root", default=None, help="rehearsal only: a folder outside the repository")
    ap.add_argument("--only", nargs="*", default=None, help="run these scripts only (the view must exist)")
    ap.add_argument("--one", default=None, help=argparse.SUPPRESS)       # the child process
    a = ap.parse_args()
    if (a.mode == "rehearsal") != bool(a.out_root):
        raise SystemExit("--out-root goes with --rehearsal, and only with it")
    cfg = config(a.mode, a.out_root)
    if a.one:
        {"view-check": check_view, "analysis": run_analysis}.get(a.one, lambda c: run_one(a.one, c))(cfg)
        return
    if a.mode == "after-last-run":
        sys.path.insert(0, str(RESULTS))
        import posthoc_callrule_analysis as CR
        missing = CR.rerun_complete()
        if any(missing.values()):
            raise SystemExit(f"REFUSED: the rerun is not complete (arm-S records missing: {missing})")
        if not (cfg["analysis"] / "analysis.json").exists():
            raise SystemExit(f"REFUSED: run results/posthoc_callrule_analysis.py --after-last-run first ({cfg['analysis']})")
    steps = list(a.only) if a.only else list(STEPS)
    if not a.only:
        build_view(cfg)
    todo = (["view-check"] if not a.only else []) + (["analysis"] if a.mode == "rehearsal" and not a.only else []) + steps
    child = [sys.executable, str(Path(__file__).resolve()), "--" + a.mode] + (["--out-root", a.out_root] if a.out_root else [])
    for step in todo:
        print(f"\n=== {step} ({a.mode})", flush=True)
        log = cfg["out"] / "logs" / f"{step}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        p = subprocess.run(child + ["--one", step], cwd=REPO, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        log.write_text(p.stdout)
        tail = p.stdout.rstrip().splitlines()
        print("\n".join(x for x in tail if x.startswith(("  replaced", "  arguments", "view check", "CHECK", "REFUSED"))))
        if p.returncode:
            print("\n".join(tail[-25:]))
            raise SystemExit(f"FAILED: {step} (exit {p.returncode}); log {log}")
        print(f"  done; log {log}", flush=True)
    if a.mode == "stand-in":
        same, differing = 0, []
        for step in steps:
            for f in sorted(p for p in (cfg["out"] / step).iterdir() if p.is_file()):
                ref = REPO / "results/output" / STORED[step] / f.name
                if ref.exists() and ref.read_bytes() == f.read_bytes():
                    same += 1
                else:
                    differing.append(f"{step}/{f.name}" + ("" if ref.exists() else " (no stored file)"))
        print(f"\nstand-in: {same} files identical to the stored outputs" + (f"; DIFFERING: {differing}" if differing else "; none differs"))
        sys.exit(1 if differing else 0)


if __name__ == "__main__":
    main()
