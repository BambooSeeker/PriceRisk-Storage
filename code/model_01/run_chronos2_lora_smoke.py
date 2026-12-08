from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from chronos import Chronos2Pipeline

from market_day_samples import delivery_timestamps


ROOT = Path(__file__).resolve().parents[2]
PANEL = ROOT / "data/processed/rep_04/core_forecast_decision_panel.parquet"
MODEL_DIR = Path(os.environ.get("CHRONOS_MODEL_DIR", ROOT / "chronos_model"))
SEED = 20260909
LOOKBACK = 168
HORIZON = 24
QUANTILES = [0.1, 0.5, 0.9]
KNOWN_COVARIATE_SUFFIXES = ["load_da", "wind_da", "solar_da", "net_export"]


def set_seed() -> None:
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def covariate_names(market: str) -> list[str]:
    return [
        *(f"{suffix}_{market}" for suffix in KNOWN_COVARIATE_SUFFIXES),
        "hour_sin",
        "hour_cos",
        f"isworkingday_{market}",
    ]


def window_task(
    frame: pd.DataFrame,
    market: str,
    day: pd.Timestamp,
) -> dict[str, object] | None:
    frame = frame.set_index("timestamp_utc")
    delivery_index = delivery_timestamps(day, market)
    if len(delivery_index) != HORIZON:
        return None
    history_index = pd.date_range(
        delivery_index[0] - pd.Timedelta(hours=LOOKBACK),
        periods=LOOKBACK, freq="h", tz="UTC",
    )
    target_index = history_index.append(delivery_index)
    target_col = f"price_da_{market}"
    covariates = covariate_names(market)
    if not target_index.isin(frame.index).all():
        return None
    y = frame[target_col].reindex(target_index).to_numpy(float)
    x = frame[covariates].reindex(target_index)
    if not np.isfinite(np.r_[y, x.to_numpy(float).ravel()]).all():
        return None
    return {
        "target": y,
        "past_covariates": {
            name: x[name].to_numpy(float) for name in covariates
        },
        # The non-empty keys declare which past covariates are known in the
        # future. Chronos-2 reads their future values from past_covariates
        # during TRAIN/VALIDATION slicing.
        "future_covariates": {name: None for name in covariates},
    }


def build_tasks(
    frame: pd.DataFrame,
    market: str,
    start: str,
    end: str,
) -> list[dict[str, object]]:
    days = pd.date_range(start, end, freq="D")
    tasks = []
    for day in days:
        task = window_task(frame, market, day)
        if task is not None:
            tasks.append(task)
    if not tasks:
        raise RuntimeError(f"no usable tasks for {market} {start}..{end}")
    return tasks


def make_prediction_samples(
    frame: pd.DataFrame,
    market: str,
    start: str,
    end: str,
) -> list[tuple[pd.Timestamp, pd.DataFrame, pd.DataFrame, np.ndarray]]:
    indexed = frame.set_index("timestamp_utc")
    target_col = f"price_da_{market}"
    covariates = covariate_names(market)
    samples = []
    for day in pd.date_range(start, end, freq="D"):
        target_idx = delivery_timestamps(day, market)
        hist_idx = pd.date_range(
            target_idx[0] - pd.Timedelta(hours=LOOKBACK),
            periods=LOOKBACK,
            freq="h",
            tz="UTC",
        )
        if not hist_idx.isin(indexed.index).all() or not target_idx.isin(indexed.index).all():
            continue
        hist_x = indexed[covariates].reindex(hist_idx)
        future_x = indexed[covariates].reindex(target_idx)
        actual = indexed[target_col].reindex(target_idx).to_numpy(float)
        hist_y = indexed[target_col].reindex(hist_idx).to_numpy(float)
        if not np.isfinite(np.r_[hist_y, hist_x.to_numpy(float).ravel(), future_x.to_numpy(float).ravel(), actual]).all():
            continue
        item_id = f"{market}_{day.date().isoformat()}"
        context = pd.DataFrame({"id": item_id, "timestamp": hist_idx, "target": hist_y})
        future = pd.DataFrame({"id": item_id, "timestamp": target_idx})
        for name in covariates:
            context[name] = hist_x[name].to_numpy(float)
            future[name] = future_x[name].to_numpy(float)
        samples.append((day, context, future, actual))
    return samples


def predict(
    pipeline: Chronos2Pipeline,
    samples: list[tuple[pd.Timestamp, pd.DataFrame, pd.DataFrame, np.ndarray]],
) -> pd.DataFrame:
    records = []
    for horizon in sorted({len(x[3]) for x in samples}):
        subset = [x for x in samples if len(x[3]) == horizon]
        context = pd.concat([x[1] for x in subset], ignore_index=True)
        future = pd.concat([x[2] for x in subset], ignore_index=True)
        result = pipeline.predict_df(
            context, future_df=future, prediction_length=horizon,
            quantile_levels=QUANTILES, id_column="id", timestamp_column="timestamp",
            target="target", batch_size=64, context_length=LOOKBACK,
        )
        actual_lookup = {day.date().isoformat(): actual for day, _, _, actual in subset}
        for item_id, group in result.groupby("id", sort=False):
            market, date_text = item_id.split("_", 1)
            actual = actual_lookup[date_text]
            group = group.sort_values("timestamp")
            for hour, (_, row) in enumerate(group.iterrows()):
                records.append({
                    "market": market, "date": date_text, "hour": hour,
                    "timestamp_utc": pd.Timestamp(row["timestamp"]).isoformat(),
                    "actual": float(actual[hour]), "q10_raw": float(row["0.1"]),
                    "q50": float(row["0.5"]), "q90_raw": float(row["0.9"]),
                })
    return pd.DataFrame(records)


def calibrate(frame: pd.DataFrame, target_coverage: float = 0.8) -> tuple[pd.DataFrame, float]:
    score = np.maximum(
        frame["q10_raw"].to_numpy() - frame["actual"].to_numpy(),
        frame["actual"].to_numpy() - frame["q90_raw"].to_numpy(),
    )
    score = np.maximum(score, 0.0)
    n = len(score)
    rank = min(n - 1, int(np.ceil((n + 1) * target_coverage)) - 1)
    radius = float(np.sort(score)[rank])
    out = frame.copy()
    out["q10"] = out["q10_raw"] - radius
    out["q90"] = out["q90_raw"] + radius
    return out, radius


def metrics(frame: pd.DataFrame) -> dict[str, object]:
    err = frame["actual"] - frame["q50"]
    inside = (frame["q10"] <= frame["actual"]) & (frame["actual"] <= frame["q90"])
    crossing = (frame["q10"] > frame["q50"]) | (frame["q50"] > frame["q90"])
    return {
        "n_rows": int(len(frame)),
        "n_days": int(frame["date"].nunique()),
        "MAE": float(np.abs(err).mean()),
        "RMSE": float(np.sqrt(np.mean(err**2))),
        "PICP80": float(inside.mean()),
        "mean_interval_width": float((frame["q90"] - frame["q10"]).mean()),
        "q_order_valid": bool(not crossing.any()),
        "quantile_crossing_rows": int(crossing.sum()),
        "finite": bool(np.isfinite(frame[["actual", "q10", "q50", "q90"]].to_numpy()).all()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-month", default="2023-12")
    parser.add_argument("--markets", nargs="+", default=["FR", "ES"])
    parser.add_argument("--train-steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    set_seed()

    frame = pd.read_parquet(PANEL).sort_values("timestamp_utc")
    test_start = pd.Timestamp(f"{args.test_month}-01", tz="UTC")
    test_end = test_start + pd.offsets.MonthEnd(1)
    val_start = test_start - pd.offsets.MonthBegin(1)
    val_end = test_start - pd.Timedelta(hours=1)
    train_end = val_start - pd.Timedelta(hours=1)
    out_root = ROOT / "experiments/MODEL-01-deep-probabilistic-baseline/results/chronos2_lora_smoke"
    out_root.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, object] = {
        "experiment": "MODEL-01",
        "model": "Chronos-2-probabilistic-LoRA",
        "run": f"smoke_{args.test_month}",
        "reproduction_mode": "official_pretrained_lora_finetuning",
        "input_view": "forecast_asof",
        "seed": SEED,
        "lookback_hours": LOOKBACK,
        "horizon_hours": HORIZON,
        "quantiles": QUANTILES,
        "test_month": args.test_month,
        "train_end": str(train_end),
        "validation_start": str(val_start),
        "validation_end": str(val_end),
        "forbidden_inputs": [
            "target-hour actual load",
            "target-hour actual generation",
            "target-hour physical flow",
            "ERA5 target-hour reanalysis",
        ],
        "panel": str(PANEL),
        "panel_sha256": sha256(PANEL),
        "lora_config": {
            "r": 8,
            "lora_alpha": 16,
            "lora_dropout": 0.05,
            "target_modules": [
                "self_attention.q",
                "self_attention.k",
                "self_attention.v",
                "self_attention.o",
                "output_patch_embedding.output_layer",
            ],
        },
        "train_steps": args.train_steps,
        "batch_size": args.batch_size,
        "markets": {},
    }

    for market in args.markets:
        train_tasks = build_tasks(
            frame, market, "2018-01-01", train_end.strftime("%Y-%m-%d")
        )
        val_tasks = build_tasks(
            frame, market, val_start.strftime("%Y-%m-%d"), val_end.strftime("%Y-%m-%d")
        )
        val_samples = make_prediction_samples(
            frame, market, val_start.strftime("%Y-%m-%d"), val_end.strftime("%Y-%m-%d")
        )
        test_samples = make_prediction_samples(
            frame, market, test_start.strftime("%Y-%m-%d"), test_end.strftime("%Y-%m-%d")
        )
        if not val_samples or not test_samples:
            raise RuntimeError(f"missing validation/test samples for {market}")

        print(f"{market}: train_tasks={len(train_tasks)} val_tasks={len(val_tasks)} test_days={len(test_samples)}", flush=True)
        pipeline = Chronos2Pipeline.from_pretrained(
            MODEL_DIR,
            local_files_only=True,
            device_map="cuda",
            torch_dtype=torch.float32,
        )
        adapter_dir = out_root / market / "adapter"
        tuned = pipeline.fit(
            inputs=train_tasks,
            validation_inputs=val_tasks,
            prediction_length=HORIZON,
            finetune_mode="lora",
            lora_config=manifest["lora_config"],
            context_length=LOOKBACK,
            learning_rate=1e-5,
            num_steps=args.train_steps,
            batch_size=args.batch_size,
            output_dir=out_root / market,
            finetuned_ckpt_name="adapter",
            remove_printer_callback=True,
            logging_steps=max(1, min(25, args.train_steps)),
            save_strategy="steps",
            save_steps=max(1, min(50, args.train_steps)),
            eval_strategy="steps",
            eval_steps=max(1, min(50, args.train_steps)),
        )
        val_raw = predict(tuned, val_samples)
        _, radius = calibrate(val_raw)
        test_raw = predict(tuned, test_samples)
        # Apply the validation-only radius to the held-out test predictions.
        test_cal = test_raw.copy()
        test_cal["q10"] = test_raw["q10_raw"] - radius
        test_cal["q90"] = test_raw["q90_raw"] + radius
        val_cal, _ = calibrate(val_raw)
        val_raw.to_csv(out_root / market / "validation_raw.csv", index=False)
        val_cal.to_csv(out_root / market / "validation_calibrated.csv", index=False)
        test_raw.to_csv(out_root / market / "test_raw.csv", index=False)
        test_cal.to_csv(out_root / market / "test_calibrated.csv", index=False)
        result = {
            "train_tasks": len(train_tasks),
            "validation_days": int(val_cal["date"].nunique()),
            "test_days": int(test_cal["date"].nunique()),
            "validation_radius": radius,
            "validation_raw": metrics(val_raw.assign(q10=val_raw.q10_raw, q90=val_raw.q90_raw)),
            "validation_calibrated": metrics(val_cal),
            "test_raw": metrics(test_raw.assign(q10=test_raw.q10_raw, q90=test_raw.q90_raw)),
            "test_calibrated": metrics(test_cal),
            "adapter_files": sorted(str(p.relative_to(out_root / market)) for p in adapter_dir.rglob("*") if p.is_file()),
        }
        manifest["markets"][market] = result
        print(json.dumps({market: result}, indent=2), flush=True)

    manifest["package_versions"] = {
        "chronos-forecasting": "2.2.2",
        "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
        "peft": __import__("peft").__version__,
    }
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
