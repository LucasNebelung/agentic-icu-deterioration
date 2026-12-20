# agent

The agent of the B.Sc. thesis: MIRA (Ferber et al.) ported to MIMIC-III, with the enforced information boundary
(every tool reads the record only up to the window's end), the free-text notes and the bedside monitor. It answers
sections 1A and 1B (patient status, acute problems) for one 30-minute window, like the Oracle. Nobody is on the line:
the agent reads the record through its tools. Both arms have the same eight reading tools, `Plan` and
`Finish`; arm B is also given the reading of the LightGBM deterioration model with the handover. The agent's own
calls run without thinking, the planning call (`Plan`) with it; a run ends after 10 replies without a tool call or 30 tool calls. Called `MIRA_MIMIC_III/` until 2026-11-25.

| path | what it is |
|---|---|
| `src/status_assessment.py` | the question, prompt status-v22-1ab, the Finish schema |
| `src/mimic_tools.py`, `mimic_tool_execs.py` | the tools and what they return (`tools_for_arm("A"/"B")`) |
| `src/mimic_vitals_model.py` | arm B's reading: reads the official LightGBM table, one fixed path (`lightgbm_deterioration_model/runs/lgbm_official_v2/`) |
| `src/mimic_availability.py`, `mimic_clock.py` | when a record becomes available; the clock of a run |
| `src/mimic_assistants.py`, `runs/run_mimic.py`, `llm_compat.py` | the agent's loop, one run, the model calls (thinking per call, trace) |
| `src/raw/` | data, local only: cohort, traces, `evaluable_outputs/` (the agent's answers) |
| `tools/run_official_agents.py`, `tools/vllm_session.sh` | the official runs on the IU GPU (vLLM; Qwen4 and MedGemma 2); a failed run is repeated once |
| `tools/run_status_batch.py`, `render_status_run.py`, `plot_tool_use.py` | single development runs and how to read them |
| `tools/leakage_audit.py`, `canary_test.py`, `checks/` | the leakage checks and their recorded results |
| `tools/build_*`, `convert_*`, `fetch_*`, `draw_cohort_flow.py` | how the cohort, the split and the availability tables were built (already run; kept so they can be rerun) |
| `tools/test_llm_retry.py`, `test_run_paths.py` | checks of the model calls and of every path a run can take (offline, fake model) |
| `.venv-wfdb/` | the Python environment the agent and the feature builders run in |

How to run: [../README.md](../README.md). MIT licence (MIRA): `LICENSE`.

The subject split takes the mimic3-benchmarks partition from FIDDLE's published population files for FIDDLE's
patients (`tools/build_splits.py`, already run; the split is frozen in `oracle/runs/splits_v6` and `splits_v7_add`).
Those files lived in `agent/FIDDLE/` until 2026-12-03 and are now with the other datasets
(`~/!Developing_Code/Datasets/fiddle-mimic3-population`, linked as `datasets/fiddle-mimic3-population`); nothing
in a run reads them.
