"""The laboratory's own reference range for a lab row, by its payload name.

MIMIC-III ``LABEVENTS`` carries no range, only an "abnormal" flag. The ranges the
treating team read come from MIMIC-IV's ``labevents`` - the same BIDMC laboratory, the
same assays - and live in the MIRA port (``mimic_lab_reference.py``, looked up by
``mimic_items.reference_range``). This module is only the adapter from ICU Gold's lab
names ("Potassium (Blood)") to that lookup, so the Oracle, the console and the agent all
show the same lab-reported range, and none shows a textbook one (2026-09-23).
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Optional

_NAME = re.compile(r"^(.*) \(([^()]*)\)$")


@lru_cache(maxsize=None)
def _items():
    from .extract import load_concepts
    return load_concepts()[0]


def for_name(name: str, sex: Optional[str] = None) -> Optional[list]:
    """``[low, high]`` for an ICU Gold lab name, or None when the lab reported none."""
    match = _NAME.match(str(name or "").strip())
    label, fluid = (match.group(1), match.group(2)) if match else (name, None)
    ref = _items().reference_range(label, fluid, sex)
    return None if ref is None else [ref[0], ref[1]]
