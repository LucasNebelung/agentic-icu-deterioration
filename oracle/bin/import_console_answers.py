#!/usr/bin/env python
"""Bring a physician's answers from the e-mailed HTML console back into runs/reviews. B.Sc.

    python oracle/bin/import_console_answers.py StatusReview_answers_oracle_validation_v3_P01.json

The file comes from the "Download answers" button of a file made by tools/export_console_html.py. Each answer is
replayed through Console.submit, in the order it was given - corrections too, as new revisions - so the review
file is the one a sitting at the server would have written (view, block, crossover row, what was on screen,
changed_from_suggestion). Only the time stamp and the seconds spent are the browser's; the records say
"submitted_via": "html_export". Refuses a file whose run id no longer matches the set (the set or the console
changed after the export). Importing the same file twice adds nothing.
"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve()
GOLD = HERE.parents[1]
sys.path.insert(0, str(GOLD / "tools"))
from export_console_html import console_for  # noqa: E402

FORMAT = "status_review_html_answers_v1"


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("answers", type=Path)
    p.add_argument("--runs", type=Path, default=GOLD / "runs", help="where the set lives")
    p.add_argument("--out", type=Path, default=GOLD / "runs" / "reviews")
    a = p.parse_args()
    data = json.loads(a.answers.read_text(encoding="utf-8"))
    if data.get("format") != FORMAT:
        raise SystemExit(f"not an answers file of the HTML console ({data.get('format')})")
    setdir = (a.runs / data["set"]).resolve()

    def console_with(view):
        # --blind (2026-12-14) is part of the run id; the file says whether its console had it
        return console_for(setdir, data["operator"], view, a.out.resolve(),
                           time_critical=data.get("time_critical", False), controls=data.get("controls", False),
                           blind=bool(data.get("blind", False)) and view == "suggestion")

    if "view" in data:
        console = console_with(data["view"])
    else:
        # The downloaded answers carry no view; the run id depends on it (2026-11-18: a --view
        # suggestion file was checked against the crossover default and refused). Take the view
        # whose console has the file's run id.
        console = next((c for c in map(console_with, ("suggestion", "crossover", "evidence", "raw"))
                        if c.run_id == data["run_id"]), None) or console_with("crossover")
    if console.run_id != data["run_id"]:
        raise SystemExit(f"run id {data['run_id']} in the file, {console.run_id} for {data['set']} now: the set or "
                         "the console changed after the export; import by hand")
    added = skipped = 0
    for answer in data["answers"]:
        key = (answer["alias"], answer["window_id"])
        if tuple(console.queue[answer["index"]]) != key:
            raise SystemExit(f"answer {answer['index']}: {key} is not that half hour of the sitting")
        prior = console.saved.get(key)
        if prior and prior["revision"] >= answer["revision"]:
            skipped += 1
            continue
        console.started[key] = time.monotonic() - float(answer.get("elapsed_seconds_since_open") or 0)
        console.submit({"index": answer["index"], "expected_revision": answer["revision"] - 1,
                        "review": answer["review"]})
        # the browser's time stamp, and where the answer came from
        lines = console.records_path.read_text(encoding="utf-8").splitlines()
        record = json.loads(lines[-1])
        record.update(written_at=answer["written_at"], submitted_via="html_export",
                      html_built_at=data.get("built_at"), html_exported_at=data.get("exported_at"))
        lines[-1] = json.dumps(record, ensure_ascii=False)
        console.records_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        console.saved[key] = record
        added += 1
    answered = sum(k in console.saved for k in console.queue)
    print(f"{data['operator']}: {added} answers added, {skipped} already there; {answered} of {len(console.queue)} "
          f"half hours answered -> {console.records_path}")


if __name__ == "__main__":
    main()
