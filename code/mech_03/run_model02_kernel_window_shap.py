"""KernelSHAP and WindowSHAP for checkpointed rolling MODEL-02 models."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import shap
import torch


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/model_02"))
from run_causal_tailshapformer import (  # noqa: E402
    CausalTailSHAPformer,
    collect_rolling_samples,
    feature_names,
    to_arrays,
)


PANEL = ROOT / "data/processed/rep_04/core_forecast_decision_panel.parquet"
DEFAULT_CHECKPOINTS = (
    ROOT / "experiments/MECH-03-graph-shap-attribution/results/model02_checkpoints_20260918"
)
DEFAULT_OUT = (
    ROOT / "experiments/MECH-03-graph-shap-attribution/results/predictive_shap_20260918"
)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 20260918


def scalar_prediction(model, hy, hx, fx, valid_hours):
    with torch.no_grad():
        output = model(
            torch.as_tensor(hy, dtype=torch.float32, device=DEVICE),
            torch.as_tensor(hx, dtype=torch.float32, device=DEVICE),
            torch.as_tensor(fx, dtype=torch.float32, device=DEVICE),
        )[..., 1]
    return output[:, :valid_hours].mean(dim=1).cpu().numpy()


def kernel_values(predictor, groups: int) -> tuple[np.ndarray, float, float, float]:
    baseline = np.zeros((1, groups), dtype=float)
    foreground = np.ones((1, groups), dtype=float)
    explainer = shap.KernelExplainer(predictor, baseline)
    values = np.asarray(
        explainer.shap_values(foreground, nsamples=2 ** groups, silent=True), float
    ).reshape(-1)
    baseline_value = float(np.asarray(explainer.expected_value).reshape(-1)[0])
    full_value = float(predictor(foreground)[0])
    error = abs(baseline_value + values.sum() - full_value)
    return values, baseline_value, full_value, error


def select_days(arrays) -> list[tuple[int, str]]:
    actual = arrays[3]
    masks = arrays[4]
    daily_peak = np.array([np.max(np.abs(y[m])) for y, m in zip(actual, masks)])
    daily_mean = np.array([np.mean(y[m]) for y, m in zip(actual, masks)])
    typical = int(np.argmin(np.abs(daily_mean - np.median(daily_mean))))
    tail = int(np.argmax(daily_peak))
    return [(typical, "typical"), (tail, "tail")]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-root", type=Path, default=DEFAULT_CHECKPOINTS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--markets", nargs="+", default=["FR", "ES"])
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    frame = pd.read_parquet(PANEL)
    feature_rows, window_rows, checks = [], [], []
    for market in args.markets:
        samples = collect_rolling_samples(frame, market)
        for month in pd.date_range("2023-01", "2023-12", freq="MS"):
            month_key = month.strftime("%Y-%m")
            checkpoint_path = args.checkpoint_root / market / month_key / "model_checkpoint.pt"
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            model = CausalTailSHAPformer(
                n_covariates=len(checkpoint["feature_names"]),
                use_variable_mask=checkpoint["use_variable_mask"],
            ).to(DEVICE)
            model.load_state_dict(checkpoint["state_dict"])
            model.eval()
            month_samples = [item for item in samples if item[0].strftime("%Y-%m") == month_key]
            arrays = to_arrays(
                month_samples, checkpoint["y_mean"], checkpoint["y_std"],
                checkpoint["x_mean"], checkpoint["x_std"],
            )
            hy, hx, fx, _, masks, days, _ = arrays
            with torch.no_grad():
                predicted = model(
                    torch.from_numpy(hy).to(DEVICE), torch.from_numpy(hx).to(DEVICE),
                    torch.from_numpy(fx).to(DEVICE),
                )[..., 1].cpu().numpy() * checkpoint["y_std"] + checkpoint["y_mean"]
            saved = pd.read_csv(
                args.checkpoint_root / market / month_key / "test_predictions_calibrated.csv"
            ).q50.to_numpy(float)
            flattened = np.concatenate([predicted[i, masks[i]] for i in range(len(days))])
            checks.append({
                "market": market, "month": month_key,
                "maximum_q50_reproduction_error": float(np.max(np.abs(flattened - saved))),
                "checkpoint": str(checkpoint_path),
            })

            names = ["historical_price", "load", "wind", "solar", "exchange",
                     "residual_load", "hour_cycle", "working_day"]
            covariate_groups = [None, [0], [1], [2], [3], [4], [5, 6], [7]]
            for sample_index, state in select_days(arrays):
                sample_hy = hy[sample_index:sample_index + 1]
                sample_hx = hx[sample_index:sample_index + 1]
                sample_fx = fx[sample_index:sample_index + 1]
                valid_hours = int(masks[sample_index].sum())

                def feature_predict(coalitions):
                    coalitions = np.asarray(coalitions, float)
                    batch = len(coalitions)
                    batch_hy = np.repeat(sample_hy, batch, axis=0)
                    batch_hx = np.repeat(sample_hx, batch, axis=0)
                    batch_fx = np.repeat(sample_fx, batch, axis=0)
                    for row in range(batch):
                        if coalitions[row, 0] < 0.5:
                            batch_hy[row] = 0.0
                        for group, columns in enumerate(covariate_groups[1:], start=1):
                            if coalitions[row, group] < 0.5:
                                batch_hx[row, :, columns] = 0.0
                                batch_fx[row, :, columns] = 0.0
                    return scalar_prediction(model, batch_hy, batch_hx, batch_fx, valid_hours) * checkpoint["y_std"] + checkpoint["y_mean"]

                values, baseline, full, error = kernel_values(feature_predict, len(names))
                for name, value in zip(names, values):
                    feature_rows.append({
                        "market": market, "month": month_key,
                        "delivery_date": days[sample_index].date().isoformat(),
                        "state": state, "feature_group": name,
                        "shap_eur_mwh": float(value), "baseline_eur_mwh": baseline,
                        "prediction_eur_mwh": full, "additivity_error": error,
                    })

                def window_predict(coalitions):
                    coalitions = np.asarray(coalitions, float)
                    batch_hy = np.repeat(sample_hy, len(coalitions), axis=0)
                    batch_hx = np.repeat(sample_hx, len(coalitions), axis=0)
                    batch_fx = np.repeat(sample_fx, len(coalitions), axis=0)
                    for row in range(len(coalitions)):
                        for window in range(7):
                            if coalitions[row, window] < 0.5:
                                batch_hy[row, window * 24:(window + 1) * 24] = 0.0
                    return scalar_prediction(model, batch_hy, batch_hx, batch_fx, valid_hours) * checkpoint["y_std"] + checkpoint["y_mean"]

                values, baseline, full, error = kernel_values(window_predict, 7)
                for window, value in enumerate(values):
                    window_rows.append({
                        "market": market, "month": month_key,
                        "delivery_date": days[sample_index].date().isoformat(),
                        "state": state, "window": window + 1,
                        "hours_before_delivery": f"{168 - window * 24}-{145 - window * 24}",
                        "shap_eur_mwh": float(value), "baseline_eur_mwh": baseline,
                        "prediction_eur_mwh": full, "additivity_error": error,
                    })

    features = pd.DataFrame(feature_rows)
    windows = pd.DataFrame(window_rows)
    check_frame = pd.DataFrame(checks)
    features.to_csv(args.output_dir / "kernelshap_feature_groups.csv", index=False)
    windows.to_csv(args.output_dir / "windowshap_price_history.csv", index=False)
    check_frame.to_csv(args.output_dir / "checkpoint_reproduction.csv", index=False)
    manifest = {
        "experiment": "MECH-03 predictive attribution",
        "markets": args.markets, "months": 12, "states_per_month": 2,
        "kernelshap_groups": 8, "windowshap_windows": 7,
        "maximum_checkpoint_reproduction_error": float(
            check_frame.maximum_q50_reproduction_error.max()),
        "maximum_kernelshap_additivity_error": float(features.additivity_error.max()),
        "maximum_windowshap_additivity_error": float(windows.additivity_error.max()),
        "device": str(DEVICE), "seed": SEED,
    }
    (args.output_dir / "MECH-03_predictive_shap_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
