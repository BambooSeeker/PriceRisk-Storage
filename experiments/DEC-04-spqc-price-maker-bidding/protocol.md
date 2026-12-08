# DEC-04 Protocol: SPQC/EPQC Price-Maker Storage Bidding

## Objective

DEC-04 transfers the Applied Energy price-maker formulation to the FR and ES
regional day-ahead energy markets. Probabilistic price trajectories, market
demand scenarios and storage offers enter one decision-dependent uncertainty
model. The output is an executable storage bid, its induced clearing-price
distribution and realised market value.

## SPQC and EPQC

For each market, delivery period and registered calendar state, estimate the
joint distribution of historical net demand and day-ahead clearing price from
the preceding 180 days. Calendar conditioning follows the reference paper's
weekday/weekend and intraday-period partition and is updated at each monthly
rolling origin.
Given demand scenario `u[t,k]` and accepted storage net offer `x[t]`, residual
demand is `u[t,k] - x[t]`. The SPQC is the conditional price density given
residual demand; EPQC `g[t,k](x[t])` is its conditional expectation. EPQCs are
constrained to be non-increasing in accepted supply, matching the convexity
condition in the reference paper.

Demand scenarios use published day-ahead load forecasts net of a seven-day
same-hour renewable persistence forecast and rolling historical forecast
errors. Price levels use calibrated probabilistic forecasts from MODEL-01.
Realised 2023 net demand and prices enter settlement only.

## Storage bidding model

Decision variables are accepted charging and discharging offers, net exchange
and SOC for every local delivery period. The objective maximises
scenario-weighted EPQC revenue net of throughput degradation cost. Constraints
enforce charge/discharge power, energy capacity, efficiency, SOC dynamics and
terminal SOC across 23/24/25-period delivery days.

Solve the nonlinear decision-dependent problem with the reference paper's
trust-region iteration. At each iteration, evaluate EPQC and its local price
decline rate, solve the resulting convex QP, and expand, retain or contract the
trust region using the registered approximation-error thresholds.

## Evaluation

Report realised profit, lower-tail daily profit, regret to perfect-information
SPQC bidding, throughput, degradation cost, induced price change and constraint
residual. Compare the nonlinear EPQC policy with the paper's linear-PQC
approximation and price-taker policy over the same full-year FR/ES delivery days.
Evaluate 120 MW, 1 GW, 1.5 GW, 2 GW and 4 GW one-hour storage portfolios to
identify the market-depth threshold at which strategic price response changes
the optimal schedule. Estimate uncertainty in paired daily profit differences
with a seven-day moving-block bootstrap.

## Reproducibility gates

- save joint-density, SPQC and EPQC parameters by market and delivery period;
- record every trust-region iterate, radius update and QP status;
- verify non-positive EPQC slopes and storage feasibility;
- settle every policy against the same realised demand and price observations;
- retain model prediction, demand scenario and bid provenance for every day.
