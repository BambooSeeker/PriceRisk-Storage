"""Build the integrated MECH-03 mechanism and predictive-attribution summary."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "experiments/MECH-03-graph-shap-attribution/results"
SCM = RESULTS / "schreyer_subgraph_20260918"
PREDICTIVE = RESULTS / "predictive_shap_20260918"
OUT = RESULTS / "integrated_20260918"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    features = pd.read_csv(PREDICTIVE / "kernelshap_feature_groups.csv")
    windows = pd.read_csv(PREDICTIVE / "windowshap_price_history.csv")
    checks = pd.read_csv(PREDICTIVE / "checkpoint_reproduction.csv")
    features["absolute_shap_eur_mwh"] = features["shap_eur_mwh"].abs()
    windows["absolute_shap_eur_mwh"] = windows["shap_eur_mwh"].abs()

    feature_summary = (
        features.groupby(["market", "state", "feature_group"], as_index=False)
        .agg(
            mean_shap_eur_mwh=("shap_eur_mwh", "mean"),
            mean_absolute_shap_eur_mwh=("absolute_shap_eur_mwh", "mean"),
        )
        .sort_values(["market", "state", "mean_absolute_shap_eur_mwh"], ascending=[True, True, False])
    )
    feature_summary.to_csv(OUT / "predictive_feature_summary.csv", index=False)

    state_pivot = feature_summary.pivot(
        index=["market", "feature_group"],
        columns="state",
        values="mean_absolute_shap_eur_mwh",
    ).reset_index()
    state_pivot["tail_to_typical_ratio"] = state_pivot["tail"] / state_pivot["typical"]
    state_pivot.to_csv(OUT / "predictive_tail_amplification.csv", index=False)

    window_summary = (
        windows.groupby(
            ["market", "state", "window", "hours_before_delivery"], as_index=False
        )
        .agg(mean_absolute_shap_eur_mwh=("absolute_shap_eur_mwh", "mean"))
        .sort_values(["market", "state", "mean_absolute_shap_eur_mwh"], ascending=[True, True, False])
    )
    window_summary.to_csv(OUT / "predictive_window_summary.csv", index=False)

    mechanism_rows = []
    with (SCM / "MECH-03_schreyer_manifest.json").open(encoding="utf-8") as handle:
        scm_manifest = json.load(handle)
    for market in ("FR", "ES"):
        linear = pd.read_csv(SCM / f"{market}_linear_scm_edges.csv")
        linear = linear.loc[linear["node"].eq(f"price_da_{market}")].copy()
        flow = pd.read_csv(SCM / f"{market}_shapley_flow_edges.csv")
        flow = flow.loc[flow["node"].eq(f"{market}_price")].copy()
        merged = linear.merge(
            flow[["parent", "mean_flow", "mean_absolute_flow", "flow_p05", "flow_p95"]],
            on="parent",
            how="outer",
        )
        merged["market"] = market
        merged = merged[["market", *[column for column in merged.columns if column != "market"]]]
        mechanism_rows.append(merged)
    mechanism = pd.concat(mechanism_rows, ignore_index=True)
    mechanism.to_csv(OUT / "price_node_mechanism_summary.csv", index=False)

    manifest = {
        "experiment": "MECH-03 integrated mechanism attribution",
        "markets": ["FR", "ES"],
        "rolling_checkpoints": int(len(checks)),
        "explained_market_month_states": int(
            features[["market", "month", "state"]].drop_duplicates().shape[0]
        ),
        "kernelshap_rows": int(len(features)),
        "windowshap_rows": int(len(windows)),
        "maximum_checkpoint_reproduction_error": float(
            checks["maximum_q50_reproduction_error"].max()
        ),
        "maximum_kernelshap_additivity_error": float(features["additivity_error"].max()),
        "maximum_windowshap_additivity_error": float(windows["additivity_error"].max()),
        "author_graph_sha256": scm_manifest["author_graph_sha256"],
        "price_node_metrics": {
            market: scm_manifest["markets"][market]["target_metrics"]
            for market in ("FR", "ES")
        },
    }
    (OUT / "MECH-03_integrated_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
