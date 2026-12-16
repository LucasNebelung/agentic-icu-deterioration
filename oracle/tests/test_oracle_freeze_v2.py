"""The official B.Sc. Oracle is frozen: prompt v9 on payload icu-gold-v4 (protocol/oracle_freeze_v2.json, 2026-12-04).

    cd oracle && python -m unittest tests.test_oracle_freeze_v2

Fails when the code would send the Oracle another prompt, schema, teacher or tier than the frozen one, or when the
extraction would build other payloads than the ones the official sets were built with. A deliberate change needs a
new freeze file and a relabel, not an edit here. Freeze v1 (prompt v7, the labels P01 read) stays pinned by
tests.test_oracle_freeze.
"""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

GOLD = Path(__file__).resolve().parents[1]
FREEZE = json.loads((GOLD / "protocol" / "oracle_freeze_v2.json").read_text(encoding="utf-8"))
RUNS = [GOLD / r for r in (*FREEZE["payloads"]["sets"], FREEZE["payloads"]["check_patients"])]

os.environ.pop("ICU_GOLD_ORACLE_VARIANT", None)
sys.path.insert(0, str(GOLD / "src"))
from icu_gold import extract, monitor_view  # noqa: E402
from icu_gold.contract import (PROMPT_PROVENANCE_V9, SCHEMA, VERSION_V4, digest, format_prompt,  # noqa: E402
                               prompt_for, provenance_for)
from icu_gold.runner import VERTEX_EFFORT, VERTEX_LOCATION, VERTEX_MODEL, WINDOWS_PER_REQUEST  # noqa: E402


def manifest(run):
    return json.loads((run / "manifest.json").read_text())


class OracleFreezeV2(unittest.TestCase):
    frozen = FREEZE["prompt"]

    def test_prompt_identity(self):
        v4 = {"version": VERSION_V4}
        self.assertEqual(self.frozen["payload_version"], VERSION_V4)
        self.assertEqual(provenance_for(v4)["prompt_version"], self.frozen["prompt_version"])
        self.assertEqual(hashlib.sha256(prompt_for(v4).encode()).hexdigest(), self.frozen["instructions_sha256"])
        self.assertEqual(PROMPT_PROVENANCE_V9["instructions_sha256"], self.frozen["instructions_sha256"])
        self.assertEqual(PROMPT_PROVENANCE_V9["verbatim_sections_sha256"], self.frozen["verbatim_sections_sha256"])
        self.assertEqual(digest(SCHEMA), self.frozen["schema_sha256"])
        self.assertEqual(WINDOWS_PER_REQUEST, self.frozen["windows_per_request"])
        self.assertEqual(monitor_view.RAW_MINUTES, self.frozen["minute_block_minutes"])
        self.assertEqual(monitor_view.VERSION, self.frozen["monitor_view_version"])
        fragments = json.dumps([list(extract.V4_NURSING_FRAGMENTS), list(extract.V4_NON_FINDING_FRAGMENTS)])
        self.assertEqual(hashlib.sha256(fragments.encode()).hexdigest(), self.frozen["nursing_fragments_sha256"])

    def test_teacher_and_tier(self):
        teacher = FREEZE["teacher"]
        self.assertEqual((VERTEX_MODEL, VERTEX_EFFORT, VERTEX_LOCATION),
                         (teacher["model"], teacher["reasoning_effort"], teacher["location"]))
        # the launcher refuses the standard tier before it reads any job
        out = subprocess.run([sys.executable, str(GOLD / "bin" / "annotate_parallel.py"), "/nonexistent",
                              "--service-tier", "standard"], capture_output=True, text=True)
        self.assertNotEqual(out.returncode, 0)
        self.assertIn("invalid choice", out.stderr)

    def test_saved_payloads_read_back(self):
        """Every built payload of the official sets and the check patients gives the prompt its manifest names."""
        built = [run for run in RUNS if (run / "manifest.json").exists()]
        if not built:
            self.skipTest("official v2 sets not on this machine (MIMIC-derived, untracked)")
        for run in built:
            m = manifest(run)
            self.assertEqual(m["version"], VERSION_V4, run.name)
            for p in m["patients"]:
                payload = json.loads((run / p["alias"] / "payload.json").read_text())
                with self.subTest(run=run.name, patient=p["alias"]):
                    self.assertEqual(digest(payload), p["payload_sha256"])
                    self.assertEqual(hashlib.sha256(format_prompt(payload).encode()).hexdigest(), p["prompt_sha256"])
                    self.assertEqual([w["end_min"] for w in payload["windows"]], p["window_ends_min"])
        sizes = FREEZE["payloads"]["patients"]
        for run in built:
            if run.relative_to(GOLD).as_posix() in sizes:
                self.assertEqual(len(manifest(run)["patients"]), sizes[run.relative_to(GOLD).as_posix()], run.name)

    @unittest.skipUnless(os.environ.get("ICU_GOLD_REBUILD_CHECK"), "set ICU_GOLD_REBUILD_CHECK=1 (needs MIMIC-III)")
    def test_extraction_rebuilds_the_frozen_payloads(self):
        """The first two patients of every set, rebuilt from MIMIC-III now, byte for byte (payload hash)."""
        from icu_gold.extract import build, connect, stay_rows
        built = [run for run in RUNS if (run / "manifest.json").exists()]
        con = connect()
        for run in built:
            pts = manifest(run)["patients"][:2]
            rows = {int(r["icustay_id"]): r for r in stay_rows(con, [p["icustay_id"] for p in pts]).to_dict("records")}
            cohort = [{**rows[int(p["icustay_id"])], "alias": p["alias"], "stratum": p["stratum"],
                       "stratum_description": p["stratum_description"],
                       "window_ends_min": [int(x) for x in p["window_ends_min"]]} for p in pts]
            with tempfile.TemporaryDirectory() as tmp:
                new = build(Path(tmp), window_scheme="realicu", annotate_windows="explicit", cohort=cohort,
                            parity=True, selection="freeze check")
            for old, fresh in zip(pts, new["patients"]):
                with self.subTest(run=run.name, patient=old["alias"]):
                    self.assertEqual(fresh["payload_sha256"], old["payload_sha256"])


if __name__ == "__main__":
    unittest.main()
