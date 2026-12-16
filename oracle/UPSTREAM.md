# RealICU upstream inspection

Inspected 2026-09-17.

## Paper

[RealICU: Do LLM Agents Understand Long-Context ICU Data? A Benchmark Beyond Behavior Imitation](https://arxiv.org/html/2605.13542v1), Shen et al., arXiv:2605.13542v1, 13 May 2026.

The source dataset is **MIMIC-IV**, not MIMIC-III. RealICU-Gold contains 930 windows from 94 patients; RealICU-Scale contains 11,862 Oracle-labeled windows. The cohort balances survival and stay duration. Gold sampling favors intervention-heavy windows, and at least two physicians review each window. Both datasets are described as test-only.

Patient Status assesses direction: improving, stable, or deteriorating. Acute Problems identifies active or imminent problems. Oracle uses full-trajectory hindsight; the paper uses Gemini-3.1-pro and reports F1 of 0.987 for each of these tasks against physician annotations. Those results do not establish quality for a different model or dataset.

Timing needs explicit specification: §3.1 describes 30-minute windows sampled every two hours; §3.3 discusses dense annotation, and Appendix A.1 subsamples Scale for evaluation. Our proposed dense 30-minute grid is an explicit adaptation. The paper identifies status-boundary ambiguity and inconsistent problem granularity as Oracle failure modes. See §§3, 5 and Appendices A/B/E.

## Repository

- Official project: <https://chengzhi-leo.github.io/RealICU-Bench/>.
- Official code: <https://github.com/chengzhi-leo/RealICU-Bench>.
- Clone: [RealICU-Bench](RealICU-Bench/).
- Pinned commit: `1cc3e3184b9a7a33b3de7c8d57e7404fa1e07083`.
- Clone command: `git clone https://github.com/chengzhi-leo/RealICU-Bench.git oracle/RealICU-Bench` from the workspace root.

The [README](RealICU-Bench/README.md) explicitly states that **Oracle label generation is not included**. Prediction/evaluation expects existing `oracle_results/`. The dataset badge remains “Coming Soon.” Do not plan on downloading the physician labels immediately.

| Component | What it contributes | Adaptation needed |
|---|---|---|
| [Oracle prompt](RealICU-Bench/prompts/oracle_prompt.py) | Two requested assessment fields plus action-review fields | Retain assessment semantics; omit action review; add temporal evidence and provenance |
| [Trajectory parser](RealICU-Bench/data_parser.py) | Event trajectory/window conventions | Build MIMIC-III adapter; expected normalized parquet is not raw MIMIC-III tables |
| [Event formatter](RealICU-Bench/utils/event_format.py) | Compact event serialization | Preserve source IDs, availability times, and units |
| [LLM client](RealICU-Bench/model/llms.py) | Provider-backed generation | Own backends in `src/icu_gold/runner.py` (Vertex, handoff) |
| [Status experiment](RealICU-Bench/experiments/patient_status_experiment.py) | Online status/problem prediction | This is not the missing hindsight label generator |
| [Status evaluation](RealICU-Bench/evaluation/eval_patient_status.py) | Upstream evaluation conventions | Add temporal episode/trigger evaluation for this thesis |

The prompt output uses `patient_assessment.overall.{label,rationale}` and `patient_assessment.active_risks[]`, with `risk_name` and `key_evidence`. It also supports `insufficient_data`; preserve this abstention even though the paper's main status task has three classes. The risks field includes emerging imminent risks as well as present problems; a controlled concept mapping is our extension.

The formatter inserts final ICU duration and, by default, outcome. Both belong exclusively to teacher context. Setting `include_icu_outcome=False` still leaves final duration, so it is insufficient for a past-only ablation.

No repository code license file was found in this checkout. The project's website license does not establish a license for all repository code. Preserve attribution and resolve redistribution terms before packaging a public derivative. This does not prevent the current local inspection and planning work.
