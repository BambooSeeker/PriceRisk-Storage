# CAL-01: directional marginal calibration

Status: input recovery and protocol preparation, 2026-10-06. No new calibration result has been selected or promoted to the manuscript.

## Frozen first execution: Graph matched reconstruction

New A800 instance on port50135 is reachable; the previous project directory is absent from the checked root and user mount locations. Reconstruct the24monthly Graph fits with the existing architecture, seed20260910,80epoch cap, original early stopping, graph mask and tail loss enabled, decision loss disabled. Save raw validation/test predictions and each checkpoint. Treat these as a newly versioned matched run; verify agreement with frozen v15 predictions separately. The candidate and reference use the same new fits even if hardware/library differences change reproduction numerically.

Candidate basis: Romano, Patterson and Candes (2019), *Conformalized Quantile Regression*, Theorem2, https://proceedings.neurips.cc/paper/8613-conformalized-quantile-regression.pdf. Apply expansion-only scores max(q10-y,0) and max(y-q90,0), each with order statistic ceil((n+1)*0.9). Truncating corrections at zero preserves the raw median and quantile order. Keep the existing Graph symmetric reference exactly: numpy.quantile(max(q10-y,y-q90,0),0.8,method='higher'). Record the finite-sample rank difference explicitly. No candidate hyperparameter sweep is performed. The preceding validation month is also used for early stopping, as in the reference; dependent rolling data and this reuse are evaluated empirically rather than assigned the exchangeable split-CQR coverage theorem.

First execution evaluates Graph forecast calibration only. Five-model decision comparisons and manuscript numerical replacement await the remaining matched inputs and operating evaluation. Save intermediate outputs monthly; preserve all v15 results.

## Research role

The paper develops a forecast-to-decision methodological framework for storage under operating risk and market impact. Forecasting models supply interchangeable probabilistic inputs. Graph-TailSHAPformer is a graph-constrained, tail-weighted forecasting component whose independent contribution is evaluated through matched component comparisons. Structural and predictive attribution characterise price formation; the current framework does not feed attribution values directly into the optimiser.

CAL-01 tests whether directional endpoint calibration improves the quality of these probabilistic inputs and their subsequent operating outcomes under a common protocol. Forecast accuracy, calibration, and realised decision value are separate endpoints.

## Required inputs

- Five models, France and Spain, all twelve frozen monthly fits used in v15.
- For every fit: raw validation q10/q50/q90, observed validation prices, local delivery date and period index, model checkpoint or immutable run identity, feature/scaling metadata, training/validation boundaries, and seed.
- Validation observations must precede the associated test month. Checkpoint inference must reproduce stored test predictions within a documented numerical tolerance before its validation predictions are accepted as belonging to the same run.
- Prefer recovering saved validation predictions. Otherwise infer from matching checkpoints. If these are unavailable, rerun a fully identified version and evaluate its reference calibration and candidate calibration together; do not splice predictions from different fits.
- Local inventory: `local_input_inventory.csv` and `input_inventory.json`. These inventory only the local frozen output directories; remote availability remains to be checked.

## Comparison design

1. Preserve the existing symmetric validation-month expansion as the reference.
2. Specify one directional endpoint calibration candidate after verifying the relevant primary method, including its score definitions, finite-sample quantile rule, and order-preserving treatment.
3. Fix the common rule before evaluating the test-year candidate. Use temporally ordered validation partitions for any parameter selection. Record that this revision was motivated by v15 test diagnostics; stronger confirmatory generalisation would require a subsequent untouched period.
4. Apply the same rule to all five forecasting methods. Report the full set of forecast metrics, lower/upper exceedance rates and interval scores, retaining each market's common dates.
5. Use frozen common scenario draws, physical constraints and the four existing CVaR weights for the decision comparison. Compare candidate versus reference calibration within each model on realised daily revenues and P5 using paired resampling.
6. Update the existing paper tables only after the predictive and decision outputs are both complete. Preserve reference outputs and source hashes.

## Evidence and decisions

An improvement is assessed through the joint pattern of calibration, interval score and realised operating value. Increased interval width alone is not a performance gain. A framework-level gain is attributed to a controlled method change with the forecaster fixed; differences across forecasters describe model dependence and applicability. Graph-specific gains require the corresponding current-version component contrasts.

After CAL-01, prioritise current-version mask/tail-weight comparisons only for the Graph component claims retained in the manuscript, followed by independent incremental-price-response evaluation of fixed policies. These tasks serve separate claims and will be integrated into the existing chapter sequence.

## Implementation identity

The local `TFTQuantile` class describes a compact TFT-style encoder, and the inverted-transformer implementation uses a custom quantile head and covariate decoder. Verify the actual executed architecture and checkpoint provenance before using standard architecture names as evidence of official-model equivalence. This identity check applies to baseline comparability irrespective of the framework positioning.
