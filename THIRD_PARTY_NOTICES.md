# Third-party notices

## MIRA (agent/)

The agent in `agent/` is a port of MIRA to MIMIC-III: its agent loop, tool scheme and LLM layer started from MIRA's
code and were then changed throughout (tools that read MIMIC-III up to the end of a time window, the status question,
the deterioration model's reading, self-hosted models).

- Source: <https://github.com/Dyke-F/MIRA>
- Paper: Ferber, D., et al. (2026). Towards autonomous medical artificial intelligence agents. *Nature, 655*,
  1282-1291. <https://doi.org/10.1038/s41586-026-10675-5>
- Licence: MIT, Copyright (c) 2026 Dyke Ferber. The full text is kept in `agent/LICENSE` and
  `LICENSES/MIT-MIRA.txt`.

## RealICU-Bench (oracle/)

The Oracle's question follows RealICU-Bench (Shen et al., 2026). `oracle/src/icu_gold/realicu_1a_1b.txt` holds
RealICU's instructions 1A and 1B verbatim. `oracle/src/icu_gold/contract.py` adapts RealICU's Oracle prompt
(`prompts/oracle_prompt.py`): the instructions 1A and 1B are taken over unchanged; the role statement, the answer
format and the evidence rules were modified (organ-domain status, an evidence and time contract, MIMIC-III instead of
MIMIC-IV). No other RealICU code is included; the upstream commit the prompt was checked against is named in
`oracle/UPSTREAM.md`.

- Source: <https://github.com/chengzhi-leo/RealICU-Bench>
- Paper: Shen et al. (2026). RealICU: Do LLM agents understand long-context ICU data? A benchmark beyond behavior
  imitation. arXiv:2605.13542.
- Licence: Apache License 2.0. The full text is in `LICENSES/Apache-2.0-RealICU-Bench.txt`.

## Data (not included)

MIMIC-III, MIMIC-IV and the MIMIC-III Waveform Database are distributed by PhysioNet. None of their data is included
here. MIMIC-III and MIMIC-IV require credentialed access and the PhysioNet Credentialed Health Data Use Agreement.
`agent/src/availability_delays.json` holds aggregate delays until a result was stored (median and 90th percentile per
laboratory test, radiology setting and culture class, each over at least 11 results), computed from MIMIC-IV 3.1; it
contains no patient-level values.
