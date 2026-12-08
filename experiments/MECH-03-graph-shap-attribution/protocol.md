# MECH-03 Protocol: SCM, Shapley Flow and SHAP Attribution

## Objective

MECH-03 connects the Schreyer causal mechanism pipeline, the SHAPformer
explanation pipeline and the graph-constrained probabilistic model.

## Causal mechanism

Execute the Linear SCM, GBT and Shapley Flow implementations from the verified
Schreyer v0.1.0 author archive for FR and ES. ERA5 and concurrent mechanism
variables follow the paper's ex-post causal view. Map the resulting author DAG
to the prospective forecasting variables before MODEL-02 training and record
every retained edge and author-code node identity.

## Predictive attribution

For all 24 frozen rolling MODEL-02 checkpoints, compute grouped KernelSHAP
values for eight registered feature families and WindowSHAP values for seven
historical-price windows. Explain one typical day and one price-tail day in
each market-month against the training-mean background. Compare mean absolute
importance by market and price state, attribution stability across rolling
origins, and tail-state amplification.

## Integrated result

The final mechanism analysis combines estimated SCM effects, nonlinear GBT
mechanisms, Shapley Flow path credits and predictive SHAP attribution. Report
path contributions, SHAP additivity error, market-specific rankings, tail-state
amplification and temporal-window stability from reproducible checkpoints.

## Acceptance gates

- record the author graph hash and every author-node-to-panel mapping;
- execute FR and ES Linear SCM, GBT and Shapley Flow from the author repository;
- record SHAP additivity error for every explained sample;
- use a fixed training-mean background within every checkpoint;
- bind every displayed attribution to a saved model checkpoint.
