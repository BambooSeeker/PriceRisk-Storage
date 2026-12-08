# DEC-06: Joint risk preference and storage price feedback

Status: protocol frozen before the 2026-10-23 computation.

## Question and controlled design

How does risk preference alter feasible portfolio schedules and realised
settlement outcomes once the portfolio changes its own clearing price?

Use France/Spain 2023 complete local delivery days and Chronos-2 LoRA's existing
calibrated margins. Portfolio: 2 GW / 2 GWh, efficiencies .95/.95, 5 EUR/MWh
throughput cost, zero initial/terminal SOC, exact charge/discharge exclusivity.
CVaR confidence .95, weights 0 and .5. Compare price-taker, linear PQC and
nonlinear EPQC schedules for each weight and dependence input (legacy versus
MECH-05's prespecified monthly projected-profit-CRPS selector). Retain the
existing linear comparator regardless of its eventual ranking.

## Consistent price uncertainty and response

Let P_s^0 be a 365-scenario baseline price trajectory constructed by MECH-05.
Let f_h be the archived monotone EPQC fitted before each test month, Lhat_h the
archived residual-load forecast, and x_h the storage net injection. Define

    Delta_h(x_h) = f_h(Lhat_h - x_h) - f_h(Lhat_h)
    Pi_s(x) = sum_h [P_sh^0 + Delta_h(x_h)] x_h - c sum_h(ch_h + dis_h).

The forecast distribution supplies baseline price uncertainty once. The
incremental response supplies the conditional effect of the new injection,
anchored at zero injection in every scenario. No second demand-error noise
is added to baseline price scenarios. This experiment uses a deterministic
conditional response increment given the forecast load; it does not estimate
stochastic response slopes. Existing DEC-04's 20-demand-scenario experiment
remains a separately versioned result.

The objective is E[Pi] - lambda CVaR_.95(-Pi). Translation equivariance gives

    mean(P^0)'x + (1+lambda)[Delta(x)'x - c throughput]
      - lambda CVaR_.95(-(P^0)'x).

Thus deterministic throughput and impact costs enter both mean and downside
risk with the correct factor (1+lambda). The zero-weight case is identical
across dependence inputs because their finite marginal means are identical.

## Optimisation and settlement

The price-taker problem uses the existing exact MILP. The linear PQC uses the
secant response slope on [-2 GW, 2 GW], anchored at zero injection. Solve its
concave quadratic risk objective with charge/discharge mode constraints using
ECOS_BB. For nonlinear EPQC use sequential local concave quadratic models,
an explicit trust radius, exact-objective acceptance, and retain the best
feasible incumbent. Record convergence and approximation error; this procedure
does not furnish a global optimality certificate for the nonlinear response.

Numerical continuation: the initial annual run used 40 trust-region iterations.
Four market-day/dependence cases reached the iteration cap with feasible
incumbents. Continue the same objective and acceptance rule with a 200-iteration
cap; this is a solver-budget revision, with no forecast/parameter/strategy
selection. Save the converged revision separately. Negative-profit-day counts
use profit < -1e-6 EUR to exclude numerical zero settlement.

Settle each fixed schedule under (i) the archived primary response and (ii) the
separately fitted monotone conditional GBT from DEC-05. In both cases anchor
the response increment at the observed price and realised residual load.
Daily outputs include absolute profit, gross revenue, throughput cost,
price-impact cost, constraint residual, and solver/trust-region status.

Report mean, P5, lower-5% expected shortfall and negative-profit days. Planned
paired contrasts: weight .5 versus zero within each strategy; each feedback
strategy versus price-taker at each weight; difference of risk effects with
and without feedback; selected versus legacy dependence. Use the same
seven-calendar-day bootstrap and 2,000 pointwise interval resamples as MECH-05.
Keep absolute results from the two settlement responses separately visible.

All source files, archived response curves/models and inputs receive SHA256
records. Existing experiment and manuscript outputs remain immutable until
completed results have been reviewed.
