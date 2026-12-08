# Experiment and exhibit index

All paths are relative to the repository after extraction of the research archive. `reference/source-data/` contains the consolidated table inputs; `reference/manuscript_tables.json` retains the manuscript's headings, units and printed values.

| Exhibits | Evidence | Code | Frozen outputs |
|---|---|---|---|
| Tables 3–4 | Five-model hourly probability forecasts | `code/model_01/`, `code/model_02/`, `code/abl_matched/scoring.py` | MODEL-01 calibrated-correction outputs; `patchtst_scale_repair_20261023`; MODEL-02 `rolling_2023_correction_20260918` |
| Tables 5–7 | Four risk weights under common battery constraints | `code/model_01/run_common_probability_decision.py`, `code/mech_05/evaluate_repaired_patch.py` | `reference/source-data/risk_daily_all_models.csv`; primary and repaired-Patch daily schedules |
| Tables 8–11 | Matched Graph architecture and loss comparisons | `code/abl_matched/` | `experiments/ABL-MATCHED-20261006/results/{matched_20261006,decision_matched}` |
| Table 12 | Fixed-marginal dependence comparison | `code/mech_05/dependence.py`, `run_dependence_experiment.py` | `experiments/MECH-05-dependence-selection/results/annual_20261023` |
| Tables 13–14,17 | Capacity response and EPQC support | `code/dec_04/run_dec04_spqc_epqc.py` | `experiments/DEC-04-spqc-price-maker-bidding/results/local_day_revision_20261006` |
| Tables 15–16 | Independent monotone GBT settlement | `code/dec_05/evaluate_independent_response.py` | `experiments/DEC-05-independent-response/results/rolling_20261006` |
| Tables 18–19 | Joint risk–feedback effects and cost decomposition | `code/dec_06/joint_optimizer.py`, `run_joint_experiment.py`, `complete_numerical_revision.py` | `experiments/DEC-06-joint-risk-feedback/results/annual_numerical_revision_20261023` |
| Tables 20–21 | Regional structural price pathways | `code/mech_03/run_mech03_schreyer_subgraph.py` | `experiments/MECH-03-graph-shap-attribution/results/schreyer_subgraph_20260918` |
| Table 22 | Predictive feature/window attribution | `code/mech_03/run_model02_kernel_window_shap.py`, `code/mech_05/audit_existing_mechanisms.py` | MECH-03 `predictive_shap_20260918`, `integrated_20260918` |

Tables 1–2 provide literature comparison and experimental settings. Table 2 is exported with the numerical tables; Table 1 is part of the article.

## Input selection and execution

- `run_common_probability_decision.py::MODELS` names the archived baseline forecasts. The original PatchTST directory remains available for version comparison; final PatchTST evaluation is `evaluate_repaired_patch.py` and `patch_decision_v2`.
- `run_dependence_experiment.py::MODELS` uses Chronos-2 LoRA, TFT and matched-full Graph. Its 365 midpoint-probability hourly samples are preserved exactly under rank rearrangement.
- `run_joint_experiment.py::{SOURCE,TREE,DEPENDENCE}` names the fixed 2 GW schedules/EPQC curves, fitted GBT models and dependence-selection records. Primary and independent settlement are stored separately.
- `complete_numerical_revision.py` records the continuation of affected nonlinear solves. The published reference is the completed numerical-revision directory.
- `run_model02_kernel_window_shap.py` expects the primary Graph checkpoint series when regenerating explanations. The release supplies its saved explanations and replay comparison; the distinct matched checkpoints are not substituted for those primary checkpoints.
- `code/rep_04/` contains feature-construction routines. They operate on upstream downloads/intermediate files; the release starts from the exact processed inputs and therefore does not require repeating API acquisition.

## Figures

The main numerical results can be reconstructed from the same hourly/daily records as the tables. The figure source-data CSVs inherited from the accepted Case Study are in `reference/source-data/accepted_v17/`. `figures/` contains the embedded, accepted manuscript artwork for traceability. `code/visualisation/plot_released_results.py` regenerates data-driven verification plots from the final results; typography and final panel assembly are separate from numerical verification.

Fig. 1 is a framework illustration with a separately maintained editable layout. Its legacy forecast insets require final synchronisation with the repaired PatchTST and primary Graph series; it is not included among the released numerical reference figures. The final forecast series used by the tables and verification are supplied in full. Figures 2–3 describe methodology; Figure 4 is the regional context; Figures 5–12 contain forecasts, dispatch, profit, capacity-response and attribution displays.

## Units and conventions

Hourly prices and quantile scores are in EUR/MWh. Battery power is MW, energy and throughput are MWh. Printed portfolio tables convert EUR/day to kEUR/day. P5 is the empirical fifth percentile of realised daily profit. PICP80 and exceedance frequencies are printed as percentages. Seven-record circular block resampling uses paired observed delivery dates. Local FR/ES delivery calendars retain 23/24/25-hour DST days.

The verification recomputes point estimates and checks the published interval endpoints against frozen bootstrap outputs. The original bootstrap routines and seeds support resampling. Fitted-model replay and full optimisation are separate executable stages described in the README.
