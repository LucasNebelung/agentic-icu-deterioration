# lightgbm_deterioration_model

The LightGBM deterioration model: trained three-class on the Oracle's training labels, read as P(deteriorating)
against a threshold, and given to the agent as arm B's tool. Moved here on 2026-11-25 (the notebook was
`ICU_Gold/LightGBM_Official.ipynb`, the builders `MIRA_MIMIC_III/ews_waveform`).

| path | what it is |
|---|---|
| `LightGBM_Deterioration_Model.ipynb` | the model of record: features, training, calibration and call, export of arm B's table. Its 936 inputs are the monitor and ECG block, the charted oxygen/ventilator values and temperature, the vasopressor dose, age, sex, body size and the clock; laboratory values and the 12 drug-class flags are built but not read (rule 8, 2026-12-07: no inputs that mirror what the treating team does) |
| `LightGBM_Hyperparameter_Search.ipynb` | the hyperparameter search of Appendix D (on development labels) |
| `LightGBM_Ablations.ipynb` | analysis only: the model of record with blocks taken away (vital signs alone, + vasopressor dose, + respiratory support, each block left out, time depth of the vital signs) or with the blocks it does not read added back (laboratory values, drug classes, both), a learning curve, and its misses by the Oracle's deteriorating organ system; out of fold on the training patients; writes `runs/lgbm_ablations/` |
| `features/scripts/` | the feature builders the notebook calls (grid, monitor, ECG, charted vitals, labs, static, clock features), run in `agent/.venv-wfdb` |
| `features/run_add_stays.sh` | how `work_add` (the 533 stays added when FIDDLE was dropped) was built |
| `features/cohort/`, `features/work_*` | cohort tables and feature work dirs, local only: `work_official_v1` (all official stays, 2-hour grid), `work_full` + `work_add` (monitor records and coverage, also read by the Oracle's payload), `work_gold_all` (the development model A3) |
| `runs/lgbm_official_v2/` | the official model: `loso_predictions.parquet` (arm B's table), `model_card.json` |
| `runs/archive/` | superseded official outputs: the 1,096-input model with laboratory values and drug flags (2026-12-06) and its ablations |
| `runs/lgbm_overall_a3`, `lgbm_overall_all`, `lgbm_domains_batch23`, `lgbm_hparam_search`, `clinical_scores*` | development models and comparisons, read by the console and the results notebook |

Run: `jupyter nbconvert --to notebook --execute --inplace lightgbm_deterioration_model/LightGBM_Deterioration_Model.ipynb`
(from the repository root).
