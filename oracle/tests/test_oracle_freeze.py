"""The B.Sc. Oracle prompt is frozen (protocol/oracle_freeze_v1.json, 2026-11-18).

Fails when the code would send the Oracle a different prompt or schema than the one the physicians
checked. A deliberate change needs a new freeze file and a new physician check, not an edit here.
"""

import hashlib
import json
import os
import sys
import unittest
from pathlib import Path

GOLD = Path(__file__).resolve().parents[1]
FREEZE = json.loads((GOLD / "protocol" / "oracle_freeze_v1.json").read_text(encoding="utf-8"))
VALIDATION_SET = GOLD / "runs" / FREEZE["validated_on"]["set"]

os.environ.pop("ICU_GOLD_ORACLE_VARIANT", None)
sys.path.insert(0, str(GOLD / "src"))
from icu_gold.contract import (PROMPT_PROVENANCE, PROMPT_VERSION, SCHEMA, VERSION,  # noqa: E402
                               digest, format_prompt)
from icu_gold.runner import WINDOWS_PER_REQUEST  # noqa: E402


class OracleFreeze(unittest.TestCase):
    frozen = FREEZE["prompt"]

    def test_prompt_identity(self):
        self.assertEqual(PROMPT_VERSION, self.frozen["prompt_version"])
        self.assertEqual(PROMPT_PROVENANCE["instructions_sha256"], self.frozen["instructions_sha256"])
        self.assertEqual(PROMPT_PROVENANCE["verbatim_sections_sha256"], self.frozen["verbatim_sections_sha256"])
        self.assertEqual(digest(SCHEMA), self.frozen["schema_sha256"])
        self.assertEqual(VERSION, self.frozen["payload_version"])
        self.assertEqual(WINDOWS_PER_REQUEST, self.frozen["windows_per_request"])

    @unittest.skipUnless(VALIDATION_SET.exists(), "validation set not on this machine (MIMIC-derived, untracked)")
    def test_validation_prompts_rebuild_byte_for_byte(self):
        """Chunk 1 of every scored patient: the exact prompt the physicians' labels came from."""
        for patient in sorted(p for p in VALIDATION_SET.iterdir() if p.is_dir() and p.name.startswith("v")):
            run = json.loads((patient / "annotation_run.json").read_text())
            payload = json.loads((patient / "payload.json").read_text())
            first = run["transports"][0]
            chunk = dict(payload, windows=[w for w in payload["windows"] if w["window_id"] in first["window_ids"]])
            with self.subTest(patient=patient.name):
                self.assertEqual(hashlib.sha256(format_prompt(chunk).encode()).hexdigest(), first["prompt_sha256"])


if __name__ == "__main__":
    unittest.main()
