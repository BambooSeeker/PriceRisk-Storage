# MODEL-02 Locked Protocol: Causal-TailSHAPformer

Version: 2026-09-18-revision-2

## Role

MODEL-02 is the paper's graph-constrained probabilistic forecasting model. It
combines the registered market graph, tail-weighted quantile learning and
rolling marginal calibration on the same prospective panel as MODEL-01. Its
price trajectories feed the paper's physical battery and price-maker bidding
layers, while SCM, GBT, Shapley Flow, KernelSHAP and WindowSHAP establish the
mechanism and attribution evidence.

## Locked data and split

- Panel: `data/processed/rep_04/core_forecast_decision_panel.parquet`
- Required panel SHA-256:
  `6294e479fce8d7100392032517e65f3e8fe6eb89651ec9a8c0f0929a3a90ce22`
- Markets: FR and ES for the first registered run.
- History: 168 hourly observations.
- Forecast horizon: one local delivery day with 23, 24 or 25 periods.
- Test: each calendar month in 2023.
- Validation: immediately preceding calendar month.
- Training ends before validation. No random split.
- Seed: `20260910`.

## Forecast-as-of input view

The target is `price_da_<market>`. Allowed inputs are:

- 168-hour historical target price;
- day-ahead load, wind, solar and scheduled commercial exchange forecasts;
- day-ahead residual-load forecast;
- deterministic calendar variables and market identifier.

The model must not read target-hour realized load, generation, physical flow,
settlement price or ERA5 reanalysis. Missing core inputs block a run; no
reduced-feature fallback is permitted.

## Model specification

1. A variable-gating layer encodes the registered market graph:
   calendar/weather and renewable/load forecasts may inform residual load;
   residual load and scheduled exchange may inform price; target price history
   enters only through the historical encoder.
2. The variable interactions are converted into a per-time-step variable gate,
   then a temporal Transformer encoder uses a causal attention mask over all
   historical positions. Decoder inputs contain only registered known-future
   covariates. This preserves temporal variation and is required for promotion.
3. A monotone quantile head emits q10, q50 and q90 for all 24 hours.
4. The objective is a tail-weighted pinball loss. Training-window extreme-price
   and negative-price periods receive additional weight while the three
   quantiles retain their proper scoring interpretation.
5. Conformal interval expansion is fitted on the validation month only and
   applied to the test month without test tuning.
6. Calibrated trajectories enter a physical storage layer containing charging,
   discharging, SOC dynamics, power and energy limits, efficiencies, terminal
   SOC and throughput degradation. The SPQC/EPQC layer then estimates the
   decision-dependent clearing-price response and computes price-maker bids by
   trust-region QP iteration.

Locked initial hyperparameters:

- hidden size 64;
- 3 encoder layers, 4 heads;
- dropout 0.1;
- AdamW learning rate `2e-3`;
- batch size 64;
- maximum 80 epochs per rolling origin, early stopping patience 8;
- `beta_tail=1.0`;
- tail threshold is the training-window 0.90 absolute-price quantile, with
  negative-price observations always included;
- target central interval coverage: 80%.

## Required outputs

Each formal run must write raw and calibrated hourly predictions, per-month
metrics, ordinary/spike/negative/high-regret seven-day figures, scenario and
decision outputs through the MODEL-01 common interface, a manifest, code hash,
panel hash, package versions and result-to-claim notes.

## Smoke gate

Before A800 training, the smoke command must verify:

```text
python code/model_02/run_causal_tailshapformer.py --smoke
```

The smoke gate is passed only if one forward pass, one backward pass, monotone
quantiles, causal-mask dimensions, finite loss and forbidden-input audit all
pass. Smoke metrics are engineering diagnostics and are excluded from the
paper's result tables.

## Promotion rule

The full 2023 rolling run may be promoted only if all monthly manifests are
complete, the prediction artifact gate passes, and MODEL-01's common decision
interface is reused without changing battery parameters or scenario rules.
MODEL-02 is paired with the registered Schreyer DAG, Linear SCM, nonlinear GBT
mechanisms and Shapley Flow path credits. KernelSHAP and WindowSHAP connect the
same graph families and temporal windows to frozen rolling forecasts.

The first A800 implementation was archived as
`results/rolling_2023_implementation_revision_0/` after an engineering audit
found that it collapsed the historical sequence before temporal encoding. It is
diagnostic only and is excluded from formal claims. Revision 2 uses local
delivery days, validation-only calibration and the final probability-to-
mechanism-to-bidding implementation described above.
