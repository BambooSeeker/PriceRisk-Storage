# Matched component ablations

Frozen before running on 6 October 2026. Framework component evaluation; no test-based hyperparameter search.

## Design

Three variants: full Graph; identical architecture with the variable-attention mask disabled; identical architecture with the tail-weighted learning and validation objective replaced by ordinary pinball loss. The temporal attention mask remains in all variants. The last comparison evaluates the complete weighting procedure, including checkpoint selection. Decision-focused loss is off in all variants. Original symmetric monthly calibration is retained in all variants. No directional-calibration candidate is introduced.

Two markets (FR, ES), all twelve 2023 monthly forecast splits, the existing frozen panel and local delivery-day construction (23/24/25 hours). Identical eligible dates and actual prices are required across variants. Training precedes the previous validation month; the target month is untouched until evaluation. Training-only scaling, 168-hour lookback, same features, architecture dimensions, optimiser, 80-epoch cap and eight-epoch stopping patience are retained.

For every market-month and variant, reset all RNGs to `20261006 + market_offset + month_number`, where offsets are FR=0 and ES=100. Enable deterministic Torch algorithms, deterministic cuDNN and disable TF32. A two-epoch duplicate fit must produce exactly identical predictions before the formal runs begin. This new paired control is compared only with its own matched ablations. A single paired seed design estimates component effects under that training design; no multi-seed confidence statement is made.

The current weighting rule uses normalised targets: `1 + I(abs(z) >= training_90th_percentile(abs(z))) + I(z < 0)`. The last term concerns prices below the training scaling mean, rather than the physical zero-price threshold. This audit preserves the implemented rule and records its semantics explicitly.

## Forecast evaluation

Primary probabilistic score: the arithmetic mean of pinball losses at tau=0.1, 0.5 and 0.9, in EUR/MWh. It is a finite-quantile score, not a full-distribution CRPS. Report MAE of q50, central 80% interval score, empirical coverage, lower and upper exceedance frequencies, and interval width. Interval score: `(u-l) + 2/alpha*(l-y)*I(y<l) + 2/alpha*(y-u)*I(y>u)`, alpha=0.2. Coverage is assessed against 0.8 jointly with interval score; greater width or coverage alone is not an improvement criterion. No MAPE is used for prices that can be zero or negative.

Hourly scores are pooled over identical observed delivery hours. Paired inference resamples complete local days, retaining all hours of each sampled day and their scoring weights. Forecast and realised-profit comparisons use 2,000 shared circular moving-block resamples of seven consecutive eligible daily records (fixed bootstrap seed 20260907). Missing-calendar-day gaps remain documented; a block means seven observed records. Confidence intervals are pointwise 95% percentile intervals. No multiplicity-adjusted significance or selected-best-weight claim is made.

## Decision evaluation

Reuse `code/model_01/run_common_probability_decision.py`, the same historical correlation estimator, 365 common random scenarios per day, and all four prespecified weights (0, 0.25, 0.5, 1). Same physical battery: 1 MW / 1 MWh, charging/discharging efficiencies 0.95, throughput charge 5 EUR/MWh, same initial and terminal SOC and mutual-exclusion constraints.

Report actual-price settlement mean daily net operating profit (EUR/day), empirical 5th percentile daily profit (EUR/day), negative-profit-day frequency, throughput (MWh/day) and perfect-information regret. These are operating cash-flow results under the specified degradation charge, not project investment returns. P5 is a quantile; scenario CVaR is the optimisation objective, not an out-of-sample measured risk metric. Bootstrap paired differences in mean profit and P5 for every weight. Never replace settlement outcomes with the optimiser's own scenario losses.

## Provenance and publication

Save every monthly checkpoint, raw validation/test forecast, calibrated test forecast, split counts, RNG seed, code/data SHA256 and software environment. Validate quantile order, aligned dates, finite predictions, actual-price equality and physical feasibility. Report all three variants, even if removing a component improves a result. Manuscript v15 remains unchanged until the comparison and model-identity audit are complete.

Scoring reference: Gneiting and Raftery (2007), Strictly Proper Scoring Rules, Prediction, and Estimation, JASA, DOI https://doi.org/10.1198/016214506000001437 .
Quantile learning reference: Koenker and Bassett (1978), Regression Quantiles, Econometrica, DOI https://doi.org/10.2307/1913643 .
