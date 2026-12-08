# MECH-05: Dependence and feasible storage-profit distributions

Status: protocol frozen before the 2026-10-23 computation.

## Research question

How does cross-hour dependence change realised storage-profit distributions
when every arm has exactly the same finite marginal price samples?

## Inputs and design

- Markets: France and Spain, 2023 local delivery days, including 23/25-hour days.
- Forecasts: archived Chronos-2 LoRA, TFT-inspired quantile and the matched
  Graph full refit from ABL-MATCHED-20261006. The Graph refit is a separate
  version from the original main-table Graph forecast.
- Common dates and actual prices must agree across all three sources.
- Margins: 365 midpoint quantiles of the existing three-knot inverse CDF.
  Dependence arms only permute these values within each delivery period.
- Dependence arms: independent; frozen legacy price-level correlation;
  rolling residual rank correlation with Ledoit-Wolf shrinkage; and two
  monthly selectors from correlations (1-a)I+aR, a in {0,.25,.5,.75,1}.
- Selectors minimise either the normalised multivariate Energy Score or the
  CRPS of profit under a fixed, feasible median-price schedule. Each scoring
  schedule uses forecasts only and stays fixed across candidate distributions.
  Profit projection scoring is a candidate selection rule, with novelty to be
  assessed against prior work after its mechanism and effects are established.
- Selection uses the latest ten available historical complete days. Earlier
  historical days estimate dependence; no test-month outcomes enter selection.
- Historical forecast errors are standardised by their lower/upper marginal
  widths. Use the preceding 180 days of archived prospective forecasts. For
  Graph, the current checkpoint's saved preceding validation month replaces
  overlapping historical forecasts. The first Chronos/TFT origin has no local
  validation export: initialise with genuine historical weekly-naive errors
  and pseudo-margins estimated before each historical day. Label this origin
  explicitly; do not call these model-specific validation forecasts.
- Correlation templates use 24 local clock hours. A repeated DST hour is
  averaged and a missing spring hour interpolated only in historical templates.
  Actual test-day prices, predictions and schedules retain all delivery periods.

## Decisions and endpoints

Use the existing exact charge/discharge-exclusive CVaR MILP, 1 MW / 1 MWh,
efficiencies .95/.95, throughput cost 5 EUR/MWh, initial and final SOC zero,
CVaR confidence .95, weights 0 and .5. At weight zero the finite means are
identical across dependence arms, so solve once and reuse the same schedule.

Report daily Energy Score divided by sqrt(horizon), normalised Variogram Score
(power .5, weights 1/period-distance), projected-profit CRPS, realised profit,
throughput, physical residual and ex-ante expected loss/CVaR. Annual economic
endpoints are mean, P5, lower-5% expected shortfall and negative-profit days.

Planned contrasts are residual versus legacy, both selected rules versus fixed
residual, and profit-selected versus energy-selected, separately by market,
forecast and risk weight. Use paired seven-calendar-day moving-block bootstrap,
2,000 resamples, with pointwise 95% intervals. Gaps in dates remain calendar gaps.
Save all comparisons; do not select a headline rule using test-year profit.

## Reproducibility

Record input/source SHA256, monthly fit and selection dates, selected weights,
shared random seeds, exact marginal equality, actual-price agreement, complete
local delivery indices, solver success and physical feasibility. Smoke outputs
and annual outputs occupy different directories. Existing results are immutable.
