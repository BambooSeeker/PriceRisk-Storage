"""Evaluate repaired PatchTST through the unchanged original decision engine."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import json
import sys
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"code/model_01"))
sys.path.insert(0, str(ROOT/"code/abl_matched"))
import run_common_probability_decision as common
from scoring import hourly_scores
from dependence import paired_intervals

SOURCE = ROOT/"experiments/MODEL-01-deep-probabilistic-baseline/results/patchtst_scale_repair_20261023"
OLD = common.MODELS["PatchTST-quantile"]


def run_market(market, output):
    threadpool_limits(1)
    out = Path(output)/market
    out.mkdir()
    frame = pd.read_csv(SOURCE/f"{market}_predictions_calibrated.csv", parse_dates=["date"])
    canonical = common.load_predictions("TFT-quantile", market)
    frame["hour"] = frame.hour.astype(canonical.hour.dtype)
    pd.testing.assert_frame_equal(frame[["date", "hour"]], canonical[["date", "hour"]])
    max_price_error = float(np.abs(frame.actual.to_numpy()-canonical.actual.to_numpy()).max())
    np.testing.assert_allclose(frame.actual, canonical.actual, atol=1e-3, rtol=0.)
    frame["actual"] = canonical.actual.to_numpy()
    old = common.load_predictions("PatchTST-quantile", market)
    scores = []
    for variant, source in [("repaired_refit", frame), ("original_archived", old)]:
        measures = hourly_scores(source)
        scores.append(dict(market=market, variant=variant, days=source.date.nunique(),
            hours=len(source), rmse=float(np.sqrt(np.mean((source.actual-source.q50)**2))),
            **{col: float(measures[col].mean()) for col in measures if col != "date"}))
    pd.DataFrame(scores).to_csv(out/"forecast_scores.csv", index=False)
    correlations = {h: common.complete_history_correlation(common.ROOT/"data/processed/rep_04/core_forecast_decision_panel.parquet", market, h)
                    for h in common.DELIVERY_HORIZONS}
    common.OUT = out
    summary = common.run_market(market, {"PatchTST-repaired": frame}, correlations, common.Battery())
    (out/"decision_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    daily = pd.read_csv(out/f"{market}_daily_metrics.csv")
    rows = []
    for weight, group in daily.groupby("risk_weight"):
        group = group.sort_values("date")
        neutral = daily[daily.risk_weight.eq(0)].sort_values("date")
        rows.append(dict(market=market, risk_weight=weight, days=len(group),
            mean_profit_eur_day=float(group.realized_profit_eur.mean()),
            p5_profit_eur_day=float(group.realized_profit_eur.quantile(.05)),
            negative_days=int(group.realized_profit_eur.lt(-1e-6).sum()),
            **paired_intervals(group.date, neutral.realized_profit_eur, group.realized_profit_eur)))
    pd.DataFrame(rows).to_csv(out/"risk_response.csv", index=False)
    return dict(market=market, days=int(frame.date.nunique()),
                max_original_price_rounding_error=max_price_error,
                physical_residual=float(daily.realized_constraint_residual.max()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    manifest = dict(status="running", started_unix=time.time(),
        source_sha256={str(p.relative_to(ROOT)): common.sha256(p) for p in [
            Path(__file__), Path(common.__file__), SOURCE/"manifest.json",
            SOURCE/"FR_predictions_calibrated.csv", SOURCE/"ES_predictions_calibrated.csv"]})
    path = args.output/"manifest.json"
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    try:
        with ProcessPoolExecutor(max_workers=2) as executor:
            jobs = [executor.submit(run_market, m, str(args.output)) for m in ("FR", "ES")]
            manifest["markets"] = []
            for job in as_completed(jobs):
                result = job.result()
                manifest["markets"].append(result)
                print(json.dumps(result), flush=True)
        for stem in ("forecast_scores", "risk_response"):
            pd.concat([pd.read_csv(args.output/m/f"{stem}.csv") for m in ("FR", "ES")]).to_csv(args.output/f"{stem}.csv", index=False)
        manifest["status"] = "completed"
    except Exception as exc:
        manifest["status"], manifest["error"] = "failed", repr(exc)
        raise
    finally:
        manifest["elapsed_seconds"] = time.time()-manifest["started_unix"]
        path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
