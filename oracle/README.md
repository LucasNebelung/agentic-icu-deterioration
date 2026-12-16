# oracle

The hindsight Oracle of the B.Sc. thesis and everything around its labels: an LLM reads the whole stay in hindsight
and labels each 30-minute window (sections 1A and 1B of RealICU, prompt v7, Gemini 3.8 Flash on Vertex). Called
`ICU_Gold/` until 2026-11-25; the Python package keeps that first name (`src/icu_gold`, after RealICU's
physician-checked "gold" labels).

| path | what it is |
|---|---|
| `src/icu_gold/contract.py` | the Oracle prompt and schema (v7), validation of its answers |
| `src/icu_gold/label_definitions.py` | the question, shared with the agent and the console |
| `src/icu_gold/extract.py`, `runner.py` | the patient payload; the model backends (Vertex for the official labels) |
| `protocol/` | the frozen protocol: sampling seeds, Oracle freeze, labelling stages. Never edited |
| `bin/build_official_sets.py`, `bin/annotate_parallel.py`, `bin/annotate.py` | the official sample and its labelling |
| `bin/build_eligible_pool.py`, `eligible_pool.py`, `clock_screen.py`, `freeze_splits.py`, `build_split_run.py` | how the eligible pool and the split were made (already run) |
| `tools/label_review_gui.py` (+ `review_web/`) | the Status Review console, port 8790 |
| `bin/build_oracle_validation.py`, `oracle_key_findings.py`, `add_oracle_practice.py`, `draw_controls.py` | the physicians' Oracle-check set |
| `tools/export_console_html.py` (+ `review_html/`), `bin/import_console_answers.py`, `tools/summarise_reviews.py` | the e-mailable HTML file, its answers, the agreement summary |
| `bin/vertex_smoke.py` | helper: a test call to Vertex AI on a synthetic patient |
| `tests/` | unit tests: `python -m unittest tests.test_oracle_freeze` etc. from here; `python tests/test_review_ui.py`, `python tests/test_pipeline.py` |
| `runs/` | labels, payloads, reviews: local only |
| `RealICU-Bench/` | the upstream clone the prompt is checked against (`UPSTREAM.md`) |

How to run: [../README.md](../README.md).
