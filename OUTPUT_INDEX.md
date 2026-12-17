# Experiment and exhibit index

All paths are relative to the repository after extraction of the research archive. `reference/source-data/` contains the consolidated table inputs. `reference/manuscript_tables.json` retains the manuscript's headings, units and printed values.

| Exhibits | Evidence | Code | Frozen outputs |
|---|---|---|---|
| Tables 3–4 | Five-model hourly probability forecasts | `code/model_01/`, `code/model_02/`, `code/abl_matched/scoring.py` | MODEL-01 calibrated-correction outputs; `patchtst_scale_repair_20261023`; MODEL-02 `rolling_2023_correction_20260918` |
| Tables 5–7 | Four risk weights under common battery constraints | `code/model_01/run_common_probability_decision.py`, `code/mech_05/evaluate_repaired_patch.py` | `reference/source-data/risk_daily_all_models.csv`; primary and repaired-Patch daily schedules |
| Tables 8–11 | Matched Graph architecture and loss comparisons | `code/abl_matched/` | `experiments/ABL-MATCHED-20261006/results/{matched_20261006,decision_matched}` |
| Table 12 | Fixed-marginal dependence, projected profit CRPS and schedule changes | `code/mech_05/dependence.py`, `run_dependence_experiment.py` | `experiments/MECH-05-dependence-selection/results/annual_20261023` |
| Tables 13–14,17 | Capacity response and EPQC support | `code/dec_04/run_dec04_spqc_epqc.py` | `experiments/DEC-04-spqc-price-maker-bidding/results/local_day_revision_20261006` |
| Tables 15–16 | Independent monotone GBT settlement | `code/dec_05/evaluate_independent_response.py` | `experiments/DEC-05-independent-response/results/rolling_20261006` |
| Tables 18–19 | Risk, feedback, lower-tail profit and costs | `code/dec_06/joint_optimizer.py`, `run_joint_experiment.py`, `complete_numerical_revision.py`, `code/reproduce/settled_tail.py` | `experiments/DEC-06-joint-risk-feedback/results/annual_numerical_revision_20261023` |
| Tables 20–21 | Regional structural price pathways | `code/mech_03/run_mech03_schreyer_subgraph.py` | `experiments/MECH-03-graph-shap-attribution/results/schreyer_subgraph_20260918` |
| Table 22 | Predictive feature/window attribution | `code/mech_03/run_model02_kernel_window_shap.py`, `code/mech_05/audit_existing_mechanisms.py` | MECH-03 `predictive_shap_20260918`, `integrated_20260918` |

Tables 1–2 provide literature comparison and experimental settings. All 22 tables are available as CSV files under `reference/tables/`.

## Input selection and execution

- `run_common_probability_decision.py::MODELS` names the archived baseline forecasts. The original PatchTST directory remains available for version comparison; final PatchTST evaluation is `evaluate_repaired_patch.py` and `patch_decision_v2`.
- `run_dependence_experiment.py::MODELS` uses Chronos-2 LoRA, TFT and matched-full Graph. Its 365 midpoint-probability hourly samples are preserved exactly under rank rearrangement.
- `run_joint_experiment.py::{SOURCE,TREE,DEPENDENCE}` names the fixed 2 GW schedules/EPQC curves, fitted GBT models and dependence-selection records. Primary and independent settlement are stored separately.
- `complete_numerical_revision.py` records the continuation of affected nonlinear solves. The published reference is the completed numerical-revision directory.
- Forecast attribution uses the stored explanation targets in `predictive_shap_20260918`. The feature and price-window explanations refer to identical predictions. The forecasting benchmark, the matched refits and the explanation fits are separate series. The archived explanation values permit replay of the reported statistics. Recomputing the attributions from the neural networks requires their original fitted checkpoints.
- `code/rep_04/` contains feature-construction routines. They operate on upstream downloads/intermediate files. The release starts from the exact processed inputs and therefore does not require repeating API acquisition.

## Figures

See [figure sources and conditions](figures/README.md). The PNGs match the embedded figures and the vector PDFs are in `figures/vector/`. Table 19 uses historical price correlations and GBT settlement. The French example in Fig. 1 uses profit-CRPS selection and EPQC settlement.

## Units and conventions

Hourly prices are in EUR/MWh, power in MW and energy in MWh. The portfolio tables divide EUR/day by 1,000. France has 349 eligible delivery days and Spain 365. Local calendars preserve the 23- and 25-hour days. The forecast evaluation distinguishes the fifth percentile of realised profit (P5) from the mean over the lowest 5% of daily outcomes. Prospective CVaR uses the distribution of scenario losses at scheduling time.

`code/reproduce/settled_tail.py` replays 2,000 paired circular resamples for Table 18 and checks the previously archived interactions. `code/reproduce/article_checks.py` also recovers the support partition and the monthly attribution intervals. Other interval endpoints are matched to archived estimates. Table 12 contains 30 profit CRPS values. Its fixed schedule is chosen from the hourly medians, while its realised trading outcomes use reoptimised schedules.

The release retains the historical file and function names used in the experiments. Table labels follow the manuscript. `reference/portability_changes.json` maps the original source digests to portable files.
