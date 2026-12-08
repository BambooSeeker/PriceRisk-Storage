# DEC-05: fixed-schedule incremental price-response evaluation

Frozen before execution on 2026-10-06. This experiment evaluates the existing
DEC-04 schedules; it does not optimise new schedules or select forecasts using
the evaluation-year profits.

## Estimation

For each market and monthly origin, use the preceding 180 local calendar days.
Reserve the final 28 days for chronological validation. Fit histogram gradient
boosting with squared-error loss, 160 iterations, learning rate 0.05,
minimum leaf size 40, L2 penalty 1, random seed 20261006 and positive monotonicity
in residual demand. Select maximum leaf count from 7, 15 and 31 by validation
MAE, breaking ties in favour of fewer leaves. Refit on the complete past window.
Automatic random validation and early stopping are disabled.

Inputs are observed residual demand, local hour and seasonal sine/cosine pairs,
weekday status, carbon price and hydro-storage level. French inputs additionally
include RTE nuclear availability; Spanish inputs include the existing Iberian
gas-price series. Missing context is handled natively by the estimator and its
frequency is saved. Other generation and exchange outcomes are not conditioned
on while shifting residual demand. These variables describe the settlement
environment, not the forecast-time inputs of a new trading policy.

## Evaluation

For every frozen price-taking, linear-PQC and nonlinear-EPQC schedule at
120, 1000, 1500, 2000 and 4000 MW, reconstruct its exact 23/24/25-period local
delivery day. Verify observed prices and residual demand against the source
market panel. The observed settlement anchor uses the frozen DEC-04 prediction
files' `actual` series; agreement with the raw market price is checked wherever
that raw series is present. With net injection x and fixed context c, evaluate

    p_cf = p_observed + f(residual_demand - x, c) - f(residual_demand, c).

This anchoring preserves the observed price at zero injection. Apply the same
5 EUR/MWh charge on charged and discharged energy. Freeze the schedule, forecast
anchor, battery constraints and initial/terminal energy from DEC-04. Evaluate
estimated response under this separate estimator, rather than imply that
observed market prices reveal the counterfactual clearing price.

Report annual mean profit, P5, negative-profit days, absolute and percentage
gains over price taking, and paired gain intervals. Use 5000 circular moving-block
replicates of seven successive observed days with seed 20260918. Report the
share of evaluated residual-demand inputs outside the past fitting range.
The original optimisation-specific perfect-information schedule is excluded
from independent strategy rankings because it is not an oracle for this new
response relation.

## Scientific basis

- Xie and Xu, Applied Energy 390 (2025), 125824,
  https://doi.org/10.1016/j.apenergy.2025.125824: price-quota scheduling and the
  existing trust-region policy.
- Schreyer et al., Nature Communications 17 (2026), 6539,
  https://www.nature.com/articles/s41467-026-75433-7: regional structural graphs,
  nonlinear tree mechanisms and input-based what-if analysis.
- Shen et al., Applied Energy 426 (2026), 128683,
  https://doi.org/10.1016/j.apenergy.2026.128683: hourly mechanism-conditioned
  counterfactual comparisons under common historical market conditions.
- scikit-learn HistGradientBoostingRegressor documentation: implementation of
  positive feature monotonicity. The independent estimator specified above is
  this study's evaluation design, not a verbatim reproduction of these papers.
