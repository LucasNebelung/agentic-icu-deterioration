"""Canonical paths for agent.

Two mount points, because MIMIC-III comes in two access tiers that are kept
separable:

``MIMIC3_DIR``
    The clinical database.  Either the open **demo** (100 patients, no notes)
    or the credentialed full release.  The same code reads both: the source
    layer accepts ``.csv`` and ``.csv.gz`` and lowercases column names, which
    is the only difference between the two downloads.

``MIMIC3_WFDB_DIR``
    A local cache of numerics records from the MIMIC-III Waveform Database
    Matched Subset.  Open access under ODbL, and fetched per patient by
    ``tools/fetch_waveforms.py`` rather than mirrored - the full set is 2.4 TB
    and a single stay needs a few megabytes of it.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

SRC_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SRC_DIR.parent
WORKSPACE_DIR = PROJECT_DIR.parent

load_dotenv(SRC_DIR / ".env", override=False)


def _env_path(env_var: str, default: Path) -> Path:
    value = os.getenv(env_var)
    return Path(value).expanduser() if value else default


RAW_DIR = SRC_DIR / "raw"
RUNS_DIR = SRC_DIR / "runs"

_DATASETS = Path.home() / "!Developing_Code" / "Datasets"

#: The clinical database. Defaults to the open demo, which is what is mounted
#: on this machine; point it at the full release to get NOTEEVENTS.
MIMIC3_DIR = _env_path(
    "MIMIC3_DIR",
    _DATASETS
    / "mimic-iii-clinical-database-demo-1.4"
    / "mimic-iii-clinical-database-demo-1.4",
)

#: Optional columnar mirror, built by tools/convert_mimic_iii_to_parquet.py.
#: Only worth building for the full release; the demo reads fast enough as CSV.
MIMIC3_PARQUET_DIR = _env_path("MIMIC3_PARQUET_DIR", _DATASETS / "mimic-iii_parquet")

#: Local cache of waveform numerics records, laid out as on PhysioNet
#: (``pXX/pXXNNNN/record.hea`` + ``.dat``).
MIMIC3_WFDB_DIR = _env_path("MIMIC3_WFDB_DIR", _DATASETS / "mimic3wdb-matched")

#: Where the matched subset is fetched from when a record is not cached.
MIMIC3_WFDB_BASE_URL = os.getenv(
    "MIMIC3_WFDB_BASE_URL", "https://physionet.org/files/mimic3wdb-matched/1.0/"
)

#: Optional JSON of {"train": [...], "test": [...]} over ``subject_id``.
#: Unset on the demo: 100 patients do not support a split, and pretending
#: otherwise would put a held-out label on a cohort that cannot carry one.
MIMIC3_SPLIT_JSON = _env_path("MIMIC3_SPLIT_JSON", Path("/nonexistent"))

#: Run outputs.
EVALUABLE_OUTPUTS_DIR = _env_path(
    "MIRA_MIMIC_OUTPUT_DIR", RAW_DIR / "evaluable_outputs" / "baseline"
)
#: Overridable so a run on another model can sit beside the existing ones: the
#: trace name carries no model, and run_mimic deletes a same-named trace first.
TRACES_DIR = _env_path("MIRA_MIMIC_TRACES_DIR", RAW_DIR / "traces")
CASE_PREVIEWS_DIR = SRC_DIR / "formatted_outputs_mimic"
