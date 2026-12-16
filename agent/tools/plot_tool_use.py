#!/usr/bin/env python
"""The blinded agent's tool use across the half hours of one stay, as one picture.

    python tools/plot_tool_use.py <icustay_id>             # every current-prompt run of the stay, arm A
    python tools/plot_tool_use.py <icustay_id> --arm B     # the runs with the ML vitals model

2026-09-29: log tool use and show it after every run - which tools the agent called,
in what order, and how much each returned, beside what it concluded. An external review asked the
same for arm B: whether the model tool is called at all, and what came back.

Rows are the tools the agent was offered (the planner first, Finish last), columns the
assessed half hours in time order. A dot marks a call; the number beside it is the step at
which the agent made it, so the order of reading is visible; its area grows with the rows
that call served. The strips above give the agent's overall label per half hour and, where
ICU Gold has labelled the stay, the Oracle's. The same data goes to a CSV beside the PNG -
the table view. run_status_batch.py calls this after every finished run.
"""
from __future__ import annotations

import argparse
import json
import re
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PORT = Path(__file__).resolve().parents[1]
OUT = PORT / "src/raw/evaluable_outputs/status"
GOLD_RUNS = PORT.parent / "oracle" / "runs"
CURRENT = re.search(r'^STATUS_PROMPT_VERSION\s*=\s*"([^"]+)"',
                    (PORT / "src/status_assessment.py").read_text(), flags=re.M).group(1)

# Chart tokens (light surface). Direction is polarity around "no change": red and blue poles,
# a grey midpoint that recedes - the same mapping as the ICU Gold LightGBM notebooks.
SURFACE, INK, INK2, MUTED, RULE = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
LABEL = {"deteriorating": ("#e34948", "↓", "#ffffff"), "stable": ("#f0efec", "→", INK),
         "improving": ("#2a78d6", "↑", "#ffffff"), "insufficient_data": (SURFACE, "?", INK2)}


def status_version(meta):
    return (meta.get("status_prompt_provenance") or {}).get("status_prompt_version")


def load_runs(stay, arm, version=CURRENT):
    suffix = "_none" + ("" if arm == "A" else f"_arm{arm}")                    # run_mimic's naming
    runs = []
    for path in OUT.glob(f"case_{stay}_*_t*_status{suffix}.json"):
        if not re.fullmatch(rf"case_{stay}_[a-z]+_t\d+_status{suffix}", path.stem):
            continue
        run = json.loads(path.read_text())
        if status_version(run["metadata"]) != version:
            continue
        runs.append(run)
    return sorted(runs, key=lambda r: r["metadata"]["prediction_time_minutes"])


def oracle_labels(stay):
    """end_min -> the Oracle's overall label, from the newest prompt that labelled the stay."""
    best, version = {}, ""
    for manifest in GOLD_RUNS.glob("*/manifest.json"):
        for patient in json.loads(manifest.read_text()).get("patients", []):
            if patient.get("icustay_id") != stay:
                continue
            folder = manifest.parent / patient["alias"]
            resolved, payload = folder / "annotation_resolved.json", folder / "payload.json"
            if not (resolved.exists() and (folder / "annotation_run.json").exists()):
                continue
            run = json.loads((folder / "annotation_run.json").read_text())
            v = (run.get("prompt_provenance") or {}).get("prompt_version", "")
            if v < version:
                continue
            ends = {w["window_id"]: w["end_min"] for w in json.loads(payload.read_text())["windows"]}
            best = {ends[w["window_id"]]: w["patient_status"]["label"]
                    for w in json.loads(resolved.read_text())["windows"]}
            version = v
    return best, version


def calls(run):
    """One row per tool call: step (1-based, in the order made), tool, rows it served."""
    rows, before = [], 0
    for step, entry in enumerate(run.get("tool_log", []), 1):
        after = entry.get("n_accesses_after")
        served = None if after is None else max(0, after - before)
        before = after if after is not None else before
        if entry["tool"] == "Plan" and served:
            # the planner reads nothing; rows logged before its first step are the handover
            rows.append({"step": 0, "tool": "Handover", "rows_served": served})
            served = 0
        rows.append({"step": step, "tool": entry["tool"], "rows_served": served})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stay", type=int)
    ap.add_argument("--arm", default="A", choices=("A", "B"))
    ap.add_argument("--prompt", default=CURRENT, help="status prompt version to plot (default: the current one)")
    args = ap.parse_args()

    runs = load_runs(args.stay, args.arm, args.prompt)
    if not runs:
        print(f"no {args.prompt} runs for stay {args.stay}, arm {args.arm}")
        return
    oracle, oracle_version = oracle_labels(args.stay)
    table = []
    for run in runs:
        t = run["metadata"]["prediction_time_minutes"]
        agent = (((run.get("status") or {}).get("student") or {}).get("patient_status") or {}).get("label")
        for c in calls(run):
            table.append({"window_end_min": t, **c, "agent_label": agent, "oracle_label": oracle.get(t)})
    df = pd.DataFrame(table)
    stem = OUT / f"tool_use_{args.stay}_arm{args.arm}"
    df.to_csv(stem.with_suffix(".csv"), index=False)

    offered = runs[-1]["metadata"].get("tools_offered") or []
    seen = list(dict.fromkeys(df.tool))
    # since status-v20 tools_offered holds Plan and Finish too; each tool gets one row
    fixed = ("Handover", "Plan", "Finish", "FinishStatus")
    order = (["Handover", "Plan"] + [t for t in offered if t not in fixed]
             + [t for t in seen if t not in offered and t not in fixed] + ["Finish"])
    order = [t for t in order if t in seen or t in offered]
    ends = [r["metadata"]["prediction_time_minutes"] for r in runs]
    col = {t: i for i, t in enumerate(ends)}
    row = {t: i for i, t in enumerate(order)}

    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "figure.facecolor": SURFACE,
                         "axes.facecolor": SURFACE, "axes.edgecolor": RULE, "text.color": INK})
    width = max(7.5, 1.9 + 0.42 * len(ends))
    fig = plt.figure(figsize=(width, 0.9 + 0.3 * (len(order) + 3.4)))
    ax = fig.add_axes([1.45 / width, 0.13, 1 - 2.2 / width, 0.72])
    n_rows = len(order)

    # label strips: agent, then Oracle
    strips = [("agent", {r["metadata"]["prediction_time_minutes"]:
                         (((r.get("status") or {}).get("student") or {}).get("patient_status") or {}).get("label")
                         for r in runs})]
    if oracle:
        strips.append((f"Oracle ({oracle_version.rsplit('-', 1)[-1]})", oracle))
    for s, (name, labels) in enumerate(strips):
        y = -1.9 + s * 0.95
        for t, x in col.items():
            lab = labels.get(t)
            if lab is None:
                continue
            fill, glyph, ink = LABEL.get(lab, (SURFACE, "", INK2))
            ax.add_patch(plt.Rectangle((x - 0.46, y - 0.4), 0.92, 0.8, facecolor=fill, linewidth=0.6,
                                       edgecolor=RULE if lab in ("stable", "insufficient_data") else fill,
                                       hatch="////" if lab == "insufficient_data" else None))
            ax.text(x, y, glyph, ha="center", va="center", fontsize=9, color=ink, fontweight="bold")
        ax.text(-0.75, y, name, ha="right", va="center", color=INK2)

    # calls: one dot per (half hour, tool), however often it was called there
    cell = (df.groupby(["window_end_min", "tool"])
              .agg(steps=("step", lambda s: ",".join(map(str, s))), served=("rows_served", "sum"))
              .reset_index())
    sizes = cell.served.fillna(0).to_numpy(float)
    area = 14 + 110 * np.sqrt(sizes / max(sizes.max(), 1))
    ax.scatter([col[t] for t in cell.window_end_min], [row[t] for t in cell.tool], s=area,
               color=INK2, edgecolors=SURFACE, linewidths=1.2, zorder=3)
    for t, tool, steps in zip(cell.window_end_min, cell.tool, cell.steps):
        # the planner is called at every turn; its step list crowds the row, so give the count
        label = f"\u00d7{steps.count(',') + 1}" if tool == "Plan" else steps
        ax.annotate(label, (col[t], row[tool]), xytext=(6, 5), textcoords="offset points",
                    fontsize=6, color=MUTED, ha="left", va="center")
    for tool, i in row.items():
        n = int((df.tool == tool).sum())
        ax.text(len(ends) - 0.3, i, f"{n}", ha="left", va="center", color=INK2 if n else MUTED)
        ax.axhline(i, color=RULE, linewidth=0.5, zorder=0)
    ax.text(len(ends) - 0.3, -0.9, "calls", ha="left", va="center", color=MUTED)
    per = df.groupby("window_end_min").agg(n=("step", "size"), served=("rows_served", "sum"))
    for t, x in col.items():
        if t in per.index:
            ax.text(x, n_rows - 0.25, f"{per.n[t]}\n{int(per.served[t])}", ha="center", va="top",
                    fontsize=6.5, color=INK2)
    ax.text(-0.75, n_rows - 0.25, "calls\nrows read", ha="right", va="top", fontsize=6.5, color=MUTED)

    ax.set_xlim(-0.6, len(ends) - 0.4)
    ax.set_ylim(n_rows + 0.9, -2.5)
    ax.set_yticks(range(n_rows), order, color=INK)
    ax.set_xticks(range(len(ends)), [f"{e // 60}:{e % 60:02d}" for e in ends], rotation=90, color=INK2)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    meta = runs[-1]["metadata"]
    fig.text(0.01, 0.985, f"Stay {args.stay} · arm {args.arm} · {meta.get('model')} · {len(runs)} half hours",
             va="top", color=INK, fontsize=9, fontweight="bold")
    fig.text(0.01, 0.955, f"{args.prompt} · columns: window end, h:mm after ICU admission", va="top",
             color=INK2, fontsize=7)
    note = ("Dot = the calls to that tool in that half hour; numbers = the steps at which they were made; "
            "area grows with the rows served. Labels: ↓ deteriorating  → stable  "
            "↑ improving  ? insufficient data.")
    fig.text(0.01, 0.012, textwrap.fill(note, int(width * 15)), color=MUTED, fontsize=7, va="bottom")
    fig.savefig(stem.with_suffix(".png"), dpi=150)
    print(stem.with_suffix(".png"))


if __name__ == "__main__":
    main()
