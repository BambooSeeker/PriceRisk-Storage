from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from chronos import Chronos2Pipeline

from run_chronos2_lora_smoke import (
    HORIZON,
    LOOKBACK,
    MODEL_DIR,
    PANEL,
    QUANTILES,
    SEED,
    build_tasks,
    calibrate,
    covariate_names,
    make_prediction_samples,
    metrics,
    predict,
    set_seed,
    sha256,
)


ROOT = Path(__file__).resolve().parents[2]
OUT_ROOT = ROOT / "experiments/MODEL-01-deep-probabilistic-baseline/results/modern_probability/calibrated_correction_20260918/chronos2_lora_rolling_2023"
LORA_CONFIG = {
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
}


def month_range(start: str, end: str) -> list[pd.Timestamp]:
    return list(pd.date_range(start, end, freq="MS", tz="UTC"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start-month", default="2023-01")
    parser.add_argument("--end-month", default="2023-12")
    parser.add_argument("--markets", nargs="+", default=["FR", "ES"])
    parser.add_argument("--train-steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    set_seed()

    frame = pd.read_parquet(PANEL).sort_values("timestamp_utc")
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    all_manifest: dict[str, object] = {
        "experiment": "MODEL-01",
        "model": "Chronos-2-probabilistic-LoRA",
        "run": "rolling_monthly_2023",
        "reproduction_mode": "official_pretrained_lora_finetuning",
        "input_view": "forecast_asof",
        "seed": SEED,
        "lookback_hours": LOOKBACK,
        "training_prediction_length": HORIZON,
        "delivery_periods": "23/24/25 local-market periods; DST days retained in validation/test",
        "quantiles": QUANTILES,
        "panel": str(PANEL),
        "panel_sha256": sha256(PANEL),
        "base_model_dir": str(MODEL_DIR),
        "base_model_weight_sha256": sha256(MODEL_DIR / "model.safetensors"),
        "lora_config": LORA_CONFIG,
        "learning_rate": 1e-5,
        "train_steps": args.train_steps,
        "batch_size": args.batch_size,
        "interval_calibration": {
            "method": "validation_symmetric_conformal_expansion",
            "target_coverage": 0.8,
            "score": "max(q10-y, y-q90, 0)",
            "scope": "separate radius per market and rolling origin",
            "test_usage": "validation radius only; test outcomes never tune radius",
        },
        "forbidden_inputs": [
            "target-hour actual load",
            "target-hour actual generation",
            "target-hour physical flow",
            "ERA5 target-hour reanalysis",
        ],
        "months": {},
    }

    for market in args.markets:
        market_test_frames = []
        market_raw_frames = []
        for test_start in month_range(args.start_month, args.end_month):
            test_month = test_start.strftime("%Y-%m")
            val_start = test_start - pd.offsets.MonthBegin(1)
            val_end = test_start - pd.Timedelta(hours=1)
            train_end = val_start - pd.Timedelta(hours=1)
            month_root = OUT_ROOT / market / test_month
            month_root.mkdir(parents=True, exist_ok=True)
            train_tasks = build_tasks(
                frame, market, "2018-01-01", train_end.strftime("%Y-%m-%d")
            )
            val_tasks = build_tasks(
                frame, market, val_start.strftime("%Y-%m-%d"), val_end.strftime("%Y-%m-%d")
            )
            val_samples = make_prediction_samples(
                frame, market, val_start.strftime("%Y-%m-%d"), val_end.strftime("%Y-%m-%d")
            )
            test_end = test_start + pd.offsets.MonthEnd(1)
            test_samples = make_prediction_samples(
                frame, market, test_start.strftime("%Y-%m-%d"), test_end.strftime("%Y-%m-%d")
            )
            if not val_tasks or not val_samples or not test_samples:
                raise RuntimeError(f"missing samples for {market} {test_month}")
            print(
                f"{market} {test_month}: train={len(train_tasks)} "
                f"val={len(val_tasks)} test={len(test_samples)}",
                flush=True,
            )

            pipeline = Chronos2Pipeline.from_pretrained(
                MODEL_DIR,
                local_files_only=True,
                device_map="cuda",
                torch_dtype=torch.float32,
            )
            tuned = pipeline.fit(
                inputs=train_tasks,
                validation_inputs=val_tasks,
                prediction_length=HORIZON,
                finetune_mode="lora",
                lora_config=LORA_CONFIG,
                context_length=LOOKBACK,
                learning_rate=1e-5,
                num_steps=args.train_steps,
                batch_size=args.batch_size,
                output_dir=month_root,
                finetuned_ckpt_name="adapter",
                remove_printer_callback=True,
                logging_steps=max(1, min(25, args.train_steps)),
                save_strategy="steps",
                save_steps=max(1, min(50, args.train_steps)),
                eval_strategy="steps",
                eval_steps=max(1, min(50, args.train_steps)),
            )
            val_raw = predict(tuned, val_samples)
            val_cal, radius = calibrate(val_raw)
            test_raw = predict(tuned, test_samples)
            test_cal = test_raw.copy()
            test_cal["q10"] = test_raw["q10_raw"] - radius
            test_cal["q90"] = test_raw["q90_raw"] + radius
            val_raw.to_csv(month_root / "validation_raw.csv", index=False)
            val_cal.to_csv(month_root / "validation_calibrated.csv", index=False)
            test_raw.to_csv(month_root / "test_raw.csv", index=False)
            test_cal.to_csv(month_root / "test_calibrated.csv", index=False)
            market_test_frames.append(test_cal.assign(test_month=test_month))
            market_raw_frames.append(test_raw.assign(test_month=test_month))
            month_record = {
                "market": market,
                "test_month": test_month,
                "train_end": str(train_end),
                "validation_start": str(val_start),
                "validation_end": str(val_end),
                "train_tasks": len(train_tasks),
                "validation_days": int(val_cal["date"].nunique()),
                "test_days": int(test_cal["date"].nunique()),
                "validation_radius": radius,
                "validation_raw": metrics(val_raw.assign(q10=val_raw.q10_raw, q90=val_raw.q90_raw)),
                "validation_calibrated": metrics(val_cal),
                "test_raw": metrics(test_raw.assign(q10=test_raw.q10_raw, q90=test_raw.q90_raw)),
                "test_calibrated": metrics(test_cal),
                "adapter_sha256": sha256(month_root / "adapter" / "adapter_model.safetensors"),
            }
            all_manifest["months"][f"{market}_{test_month}"] = month_record
            (month_root / "manifest.json").write_text(json.dumps(month_record, indent=2) + "\n")
            print(json.dumps(month_record, indent=2), flush=True)

        combined_cal = pd.concat(market_test_frames, ignore_index=True)
        combined_raw = pd.concat(market_raw_frames, ignore_index=True)
        combined_cal.to_csv(OUT_ROOT / f"{market}_predictions_calibrated.csv", index=False)
        combined_raw.to_csv(OUT_ROOT / f"{market}_predictions_raw.csv", index=False)

    all_manifest["package_versions"] = {
        "chronos-forecasting": "2.2.2",
        "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
        "peft": __import__("peft").__version__,
    }
    (OUT_ROOT / "manifest.json").write_text(json.dumps(all_manifest, indent=2) + "\n")
    print(json.dumps(all_manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
