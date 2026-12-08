"""Evaluate MODEL-02 through the immutable MODEL-01 decision interface."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL01_CODE = ROOT / "code" / "model_01"
sys.path.insert(0, str(MODEL01_CODE))
import run_common_probability_decision as common


MODEL02_PREDICTIONS = ROOT / "experiments/MODEL-02-causal-tailshapformer/results/rolling_2023_correction_20260918"
MODEL02_OUT = ROOT / "experiments/MODEL-02-causal-tailshapformer/results/common_probability_decision_correction_20260918"


def main() -> None:
    MODEL02_OUT.mkdir(parents=True, exist_ok=True)
    (MODEL02_OUT / "figures").mkdir(parents=True, exist_ok=True)
    common.MODELS = {"Causal-TailSHAPformer": MODEL02_PREDICTIONS}
    common.OUT = MODEL02_OUT
    panel = ROOT / "data/processed/rep_04/core_forecast_decision_panel.parquet"
    if common.sha256(panel) != common.PANEL_SHA256:
        raise RuntimeError("panel hash mismatch")
    battery = common.Battery()
    summaries = {}
    for market in ("FR", "ES"):
        frames = {"Causal-TailSHAPformer": common.load_predictions("Causal-TailSHAPformer", market)}
        correlations = {
            horizon: common.complete_history_correlation(panel, market, horizon)
            for horizon in common.DELIVERY_HORIZONS
        }
        summaries[market] = common.run_market(market, frames, correlations, battery)
    figures = common.plot_results(summaries)
    manifest = {
        "experiment": "MODEL-02-common-probability-decision",
        "status_at_run": "completed",
        "model": "Causal-TailSHAPformer",
        "markets": list(summaries),
        "scenario_rule": "MODEL-01 immutable 365 Gaussian-copula joint scenarios mapped from model q10/q50/q90",
        "weekly_naive_residuals_used": False,
        "seed": common.SEED,
        "scenario_count": common.SCENARIOS,
        "alpha": common.ALPHA,
        "lambdas": list(common.LAMBDAS),
        "panel_sha256": common.PANEL_SHA256,
        "figures": figures,
        "source_prediction_manifest": str(
            (MODEL02_PREDICTIONS / "MODEL-02_rolling_manifest.json").relative_to(ROOT)
        ),
        "code_sha256": common.sha256(Path(__file__)),
    }
    (MODEL02_OUT / "MODEL-02_common_decision_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    (MODEL02_OUT / "MODEL-02_common_decision_summary.json").write_text(
        json.dumps(summaries, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "experiment": manifest["experiment"],
        "markets": {market: {"days": value["days"]} for market, value in summaries.items()},
    }, indent=2))


if __name__ == "__main__":
    main()
