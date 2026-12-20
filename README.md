# Towards agentic medical reasoning in the ICU

Code of the B.Sc. thesis *Towards agentic medical reasoning in the ICU: Combining an LLM agent with a LightGBM
deterioration model* (Lucas Nebelung, B.Sc. Applied Artificial Intelligence, IU International University of Applied
Sciences, 2026).

## The study in brief

An LLM agent reads an ICU stay from MIMIC-III through tools that return only what was charted, stored and resulted
by the end of a 30-minute window. It then answers whether the patient is deteriorating and which acute problems are
present (RealICU-Bench, instructions 1A and 1B). The agent runs in two arms:

- **Arm A** reads the record alone.
- **Arm B** is first given the reading of a LightGBM deterioration model trained on the bedside monitor.

The agent is MIRA (Ferber et al., 2026), ported to MIMIC-III. Two open-weight LLMs run both arms on a self-hosted
vLLM server: Qwen4-35B-A3B and MedGemma 2 26B-A4B. They run on 299 test patients with 3 windows each. The reference
labels come from an LLM Oracle (Gemini 3.8 Flash on Vertex AI), which reads the whole stay in hindsight. Physicians
check the Oracle's labels in a review console.

**No data is included.** MIMIC-III and MIMIC-IV are credentialed datasets (PhysioNet Credentialed Health Data Use
Agreement). This repository holds no records, extracts, cohorts, feature matrices, predictions, Oracle labels, agent
traces or stay identifiers. To run the code you need your own PhysioNet access. The only data-derived file is
`agent/src/availability_delays.json`, which holds aggregate turnaround times from MIMIC-IV (see
`THIRD_PARTY_NOTICES.md`).

## Folders

| folder | what it is |
|---|---|
| [agent/](agent/) | The LLM agent: MIRA ported to MIMIC-III. Tools with the enforced time boundary, notes and bedside monitor, arms A and B, and the official runs on a self-hosted vLLM server |
| [oracle/](oracle/) | The hindsight Oracle (labels per 30-minute window), the frozen protocol, the official samples, and the review console in which physicians check the Oracle |
| [lightgbm_deterioration_model/](lightgbm_deterioration_model/) | The LightGBM deterioration model (arm B's reading), its feature builders, the hyperparameter search and the ablations |
| [results/](results/) | The analysis behind the results chapter: the official analysis, the post hoc scripts and the figure notebook |

Each folder has its own README with a file-by-file table. Every script states its usage and options in its docstring.

## Thesis step → code

| step | code |
|---|---|
| Cohort and split | `agent/tools/build_multimodal_cohort.py`, `build_splits.py`; `oracle/bin/clock_screen.py`, `build_eligible_pool.py`, `freeze_splits.py` |
| Official samples | `oracle/bin/build_official_sets.py` (seeds in `oracle/protocol/sampling_v1.json`), rebuilt for the final Oracle prompt by `oracle/bin/build_official_v2.py` |
| Oracle labels | prompt and schema in `oracle/src/icu_gold/contract.py` (frozen: `oracle/protocol/oracle_freeze_v2.json`), payload in `extract.py`, runs on Vertex AI with `oracle/bin/annotate_parallel.py` |
| Physicians check the Oracle | `oracle/tools/label_review_gui.py`, `export_console_html.py`, `oracle/bin/import_console_answers.py`, `oracle/tools/summarise_reviews.py` |
| LightGBM deterioration model | `lightgbm_deterioration_model/LightGBM_Deterioration_Model.ipynb`, features in `features/scripts/` |
| Agent, arms A and B | prompt in `agent/src/status_assessment.py`, tools in `mimic_tools.py` and `mimic_tool_execs.py`, availability rules in `mimic_availability.py`, arm B's reading in `mimic_vitals_model.py`; official runs: `agent/tools/run_official_agents.py`, `vllm_session.sh` |
| Leakage and parity checks | `agent/tools/leakage_audit.py`, `canary_test.py`, `oracle_parity_check.py`, `oracle_text_parity_check.py`, `lgbm_input_parity_check.py`; recorded results in `agent/checks/` |
| Results | `results/official_analysis.py`, `results/Results_Figures.ipynb`, post hoc analyses `results/posthoc_*.py` |

Appendix F of the thesis lists the versions and seeds, Table 8 in Appendix B the serving settings of the agent's LLMs.
The protocol of the freeze and of every later (post hoc) step is `oracle/protocol/bsc_freeze_2026-12-08.md`. The
protocol and the code comments refer to the appendices, tables and figures of the thesis as they were numbered on the
day of writing.

**Names of the agents.** The thesis names the agents, the code and the protocol name the arms (`--arms`):

| thesis | what the agent is given | arm | runs (`<llm>`: `qwen4`, `medgemma2`) |
|---|---|---|---|
| Agent A | the record alone | A | `official_v2_<llm>` |
| Agent B | the whole LightGBM output with the handover | S | `callrule_v1_<llm>` |
| Agent P | the prediction without the SHAP explanation | Q | `ablation_v3_<llm>` |
| Agent E | the SHAP explanation only | E | `ablation_v2_qwen4`, `ablation_v1_medgemma2` |
| first runs of Agents B and P, without the sentence on the model's call | as B and P | B, R | `official_v2_<llm>`; `ablation_v2_qwen4`, `ablation_v1_medgemma2` |

## Versions in this repository

| tag | what it is |
|---|---|
| `bsc-freeze-2026-12-08` | The code at the freeze, before the test labels were unsealed (development repository: commit `ddfa261`) |
| `bsc-submission` | The code as submitted: the freeze plus what was added after the unsealing (the post hoc analyses, the ablation of the model's reading, the reruns of arms B and R with the sentence on the call, the second runs of both agents, the physician check) |

The pre-specified analysis, `results/official_analysis.py`, was committed after the freeze and before the unsealing
(development repository: tag `bsc-analysis-2026-12-09`, commit `a9952ef`, SHA-256 `723f006e…` as recorded in the
protocol). Its code is in `bsc-submission` unchanged; two of its comments were edited for publication (see below), so
the published file has a different hash.

Other tags and commits named in the protocol (for example `bsc-callrule-2026-12-19`) belong to the development
repository.

The thesis was developed in a private repository. This public repository was created for the submission without that
history. Each tag holds the tree of the matching development commit, limited to the four folders above and prepared
for publication as described below.

## Setup

Python 3.12, two environments:

- **`agent/.venv-wfdb`**: the agent, the feature builders, the checks and `results/official_analysis.py`. The usage
  lines in the scripts call it by this path. Create it with `python3.12 -m venv agent/.venv-wfdb` and
  `agent/.venv-wfdb/bin/pip install -e "agent/src[waveforms]" scipy scikit-learn lightgbm matplotlib`.
- **A second environment** for the Oracle, the notebooks and the post hoc scripts. The official runs used duckdb 1.5,
  jsonschema 4.26, lightgbm 4.7, matplotlib 3.11, numpy 2.4, optuna 5.0, pandas 3.0, pyarrow 23, scikit-learn 1.9,
  scipy 1.18, shap 0.52, statsmodels 0.14, tqdm and Jupyter (nbconvert 7.17). The Oracle calls Vertex AI through the
  Google Cloud CLI (`gcloud`).

Data locations (copy `agent/src/.env.example` to `agent/src/.env`, or export):

| variable | what |
|---|---|
| `MIMIC3_DIR` | MIMIC-III Clinical Database 1.4 (CSV) |
| `MIMIC3_PARQUET_DIR` | Parquet copy of MIMIC-III, built by `agent/tools/convert_mimic_iii_to_parquet.py` |
| `MIMIC3_WFDB_DIR` | Local cache of the MIMIC-III Waveform Database Matched Subset (numerics), filled by `agent/tools/fetch_waveforms.py` |
| `VERTEX_PROJECT` | Google Cloud project of the Oracle (or `gcloud config set project ...`) |
| `VLLM_API_KEY`, `VLLM_BASE_URL`, `VLLM_MODEL` | the self-hosted vLLM server of the agent (`agent/tools/vllm_session.sh`) |

MIMIC data may only be sent to LLM services that the PhysioNet policy on the responsible use of MIMIC with online
services allows (see the thesis, Section 3.7). In this study, the agent's LLMs ran self-hosted; the Oracle ran on
Vertex AI.

## How to reproduce

The steps follow the order in which the official results were made. Patients and windows are drawn from the seeds in
`oracle/protocol/sampling_v1.json`, so the same data give the same samples. Run each command from the folder named
in its usage line (usually the repository root or `agent/`).

1. **Data.** Download MIMIC-III 1.4, the FIDDLE population files and the waveform numerics:
   `cd agent && ./tools/fetch_mimic_bundle.sh` (it asks for your PhysioNet password once). Then convert MIMIC-III to
   Parquet (`python tools/convert_mimic_iii_to_parquet.py`) and fill the waveform cache
   (`python tools/fetch_waveforms.py --all`).
2. **When results reached the chart.** In `agent/`, run `python tools/build_lab_clock_offsets.py` and
   `python tools/build_lab_result_times.py`. The MIMIC-IV turnaround times are already in
   `agent/src/availability_delays.json`; `tools/build_availability_delays.py` rebuilds them from MIMIC-IV 3.1.
3. **Cohort, eligible pool and split.** These were built once with `agent/tools/build_multimodal_cohort.py` and
   `build_splits.py`, then `oracle/bin/clock_screen.py`, `build_eligible_pool.py` and `freeze_splits.py`
   (seeds 20260923, and 20260925 for the addendum after FIDDLE was dropped). The usage lines give the commands.
4. **Official samples and Oracle payloads.**
   ```bash
   python oracle/bin/build_official_sets.py --set test      # then --set val and --set train
   agent/.venv-wfdb/bin/python oracle/bin/build_monitor_minutes.py --pool
   python oracle/bin/build_official_v2.py                    # payload icu-gold-v4 for the frozen Oracle v9
   python oracle/bin/check_monitor_payloads.py               # every window must carry the monitor
   ```
5. **Oracle labels** (Gemini 3.8 Flash on Vertex AI, flex tier, frozen in `oracle/protocol/oracle_freeze_v2.json`):
   ```bash
   gcloud auth application-default login
   python oracle/bin/vertex_smoke.py --disable-cache          # test call on a synthetic patient
   python -u oracle/bin/annotate_parallel.py oracle/runs/official_v2_train --backend vertex --parallel 6
   ```
   Repeat the last line for `official_v2_val`, `official_v2_test_agent` and `official_v2_test_agent_retest`. Check the
   freeze with `cd oracle && python -m unittest tests.test_oracle_freeze_v2`.
6. **LightGBM deterioration model.** Run
   `jupyter nbconvert --to notebook --execute --inplace lightgbm_deterioration_model/LightGBM_Deterioration_Model.ipynb`.
   It builds the features with `features/scripts/`, trains on the Oracle's training labels and writes arm B's table
   (`lightgbm_deterioration_model/runs/lgbm_official_v2/`). `LightGBM_Ablations.ipynb` holds the ablations of
   Appendix D.
7. **Agent runs**, on a GPU with vLLM, from `agent/`:
   ```bash
   export VLLM_API_KEY=...  VLLM_PROFILE=qwen4                # or medgemma2
   tools/vllm_session.sh start user@HOST                     # vLLM with the profile's pinned model and flags, tunnel to :8000
   python tools/run_official_agents.py --k 3 --dry-run        # the queue: 299 patients x 3 windows, arms A and B
   MIRA_MIMIC_VLLM_PLANNING_EFFORT=xhigh python tools/run_official_agents.py --k 3 --outdir official_v2_qwen4
   tools/vllm_session.sh stop user@HOST
   ```
   For MedGemma 2, leave `MIRA_MIMIC_VLLM_PLANNING_EFFORT` unset and use `--outdir official_v2_medgemma2`. The repeat
   runs take the 60 windows of the 20 Oracle-retest patients (`--only alias:cutoff,...`) into
   `official_v2_<llm>_repeat`. The p90 sensitivity run is arm A only: `MIRA_AVAILABILITY_QUANTILE=p90` with
   `--first 60 --arms A`.

   These runs were added after the unsealing, with the settings of the official runs of each LLM unless noted:
   - **The rerun of arm B** (`--arms S --outdir callrule_v1_<llm>`). A code error had left one sentence, on how the
     model makes its call, out of the reading in the official arm B. Arm S is arm B with that sentence. In the thesis,
     Agent A is the official arm A and Agent B is arm S; the official arm B is reported in Appendix B.
   - **The ablation of the model's reading.** Arm E gets the explanation only and arm R the reading without the
     explanation (`--arms RE`, folders `ablation_v2_qwen4` and `ablation_v1_medgemma2`; `ablation_v1_qwen4` is
     Qwen4's first round, which planned at the default reasoning effort). Arm Q is arm R with the sentence on the call
     (`--arms Q --outdir ablation_v3_<llm>`) and is Agent P in the thesis.
   - **The second runs of both agents** on 120 windows of 40 patients. The 20 Oracle-retest patients: arm A from the
     official repeat (`official_v2_<llm>_repeat`), arm S in `callrule_v1_<llm>_repeat`. Twenty further patients in a random order: arms A
     and S in `repeat_ext_v1_<llm>`. `results/posthoc_repeat_extended.py --order` writes this order, and
     `--only-list 1 2` prints the windows for `--only`.

   `tools/ablation_text_check.py`, `tools/callrule_payload_check.py` and `checks/payload_replay_check_2026-12-19.py`
   check what these arms are sent.
8. **Leakage and parity checks**, from `agent/`, with `.venv-wfdb/bin/python`: `tools/leakage_audit.py`,
   `tools/canary_test.py`, `tools/oracle_parity_check.py`, `tools/oracle_text_parity_check.py` and
   `tools/lgbm_input_parity_check.py`. The run records are checked with `checks/clock_audit_run_records_2026-12-09.py`.
   `agent/checks/` holds the recorded results.
9. **Analysis.** `agent/.venv-wfdb/bin/python results/official_analysis.py --unseal` computes the pre-specified
   results; it refuses test folders without `--unseal`. `results/posthoc_callrule_analysis.py --after-last-run` runs
   the same analysis with arm S as Agent B, and `results/posthoc_callrule_dependents.py --after-last-run` repeats the
   further analyses that rest on Agent B. `results/posthoc_ablation_callrule.py --after-last-run` gives the ablation
   with Agents A, B, P and E as in the thesis, and `results/posthoc_repeat_extended.py --after-last-run` the two runs
   of each agent on 40 patients. Three scripts give tables of the appendix in full: `results/posthoc_effort_comparison.py`
   (Figure 10 and Table 13), `results/posthoc_llm_profile_arms.py` (Table 14) and `results/posthoc_label_checks.py`
   (Table 22). The post hoc analyses are `results/posthoc_*.py`, and the protocol has a row for each.
   `results/Results_Figures.ipynb` draws the figures.
10. **Physician check of the Oracle.** `oracle/bin/build_oracle_validation.py` draws the set,
    `oracle/tools/label_review_gui.py` opens the console, `oracle/tools/export_console_html.py` writes it as a
    single HTML file, and `oracle/tools/summarise_reviews.py` computes the agreement.

## Tests

```bash
cd oracle && python -m unittest tests.test_oracle_freeze tests.test_oracle_freeze_v2 tests.test_monitor_view \
    tests.test_parity_payload tests.test_runner_vertex && python tests/test_pipeline.py && python tests/test_review_ui.py
cd agent && for t in tools/test_*.py; do .venv-wfdb/bin/python "$t" || break; done
```

Without any data, all tests pass except three:

- `agent/tools/test_run_paths.py` runs the agent on a real stay of the local official sample (MIMIC-III).
- `oracle/tests/test_review_ui.py` needs the laboratory result times built from MIMIC-III
  (`agent/tools/build_lab_result_times.py`).
- `oracle/tests/test_pipeline.py` checks the prompt against a clone of RealICU-Bench (`oracle/UPSTREAM.md`).

With the data in place, all 14 test files pass.

## Prepared for publication

The published trees differ from the development repository only in these points:

- **Left out:**
  - all data folders listed in `.gitignore`;
  - recorded checks that contain patient-level rows (the canary reports in `agent/checks/canary/`);
  - `oracle/checks/` (checks of earlier development backends and prompts);
  - eleven development scripts that no step above uses (pilots, comparisons of development runs, a superseded table
    script and an earlier physician tool);
  - `results/posthoc_callrule_vs_b.py`, an internal check that the protocol names and the thesis does not report, and
    its values;
  - `oracle/protocol/repeat_extension_2026-12-19.json`, the patient order of the second runs, because an alias tells
    the outcome and the length of stay of a patient.
- **Notebooks:** outputs are cleared, because the notebooks print patient-level rows while they run.
- **Paths:** absolute local paths are replaced by the environment variables above (with the author's layout as the
  default) or by paths relative to the repository.
- **Patient details:**
  - Stay identifiers in usage examples and comments are replaced by placeholders.
  - Two scripts that need a specific stay (`agent/tools/test_run_paths.py`, `results/posthoc_case_traces.py`) name
    the patient by its pseudonymous alias in an official sample. They look the stay up in the local sample manifest,
    which is not published.
  - Comments and one test no longer quote details of single stays (times, events, a report header).
- **People:** names, quotations from conversations, e-mails, reviews and notes, and remarks about individual people
  are removed. Decisions keep their date; the physicians of the Oracle check appear only by their pseudonyms.
- **Planning notes:** comments and protocol rows that cite the planning notes of the development record keep the
  note's name; the notes themselves are not published.

These edits touch comments, docstrings, file paths and a few printed texts (help texts, a note written into a run
manifest, one caption of the review console). No computation is changed. Files with edited text have hashes that
differ from those of the development commits. `results/posthoc_callrule_analysis.py` checks the hash of
`results/official_analysis.py`, and `results/posthoc_ablation_callrule.py` that of `results/posthoc_ablation.py`; the
published copies accept the hash of the published file as well.

## Licence

MIT (`LICENSE`). `agent/` is derived from MIRA (MIT). The Oracle's question takes over RealICU-Bench's
instructions 1A and 1B (Apache 2.0). Details and licence texts: `THIRD_PARTY_NOTICES.md`, `LICENSES/`.
