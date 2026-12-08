"""MODEL-01 modern probability table runner.

The runner uses one audited sample constructor and one rolling-origin split for
all modern models. It supports a short smoke mode and the formal 2023 run.
No target-hour realized variables or ERA5 reanalysis are read.

Model labels are deliberately specific:
* TFT-quantile: temporal-fusion-style gated recurrent quantile forecaster.
* iTransformer-quantile: inverted-variable transformer quantile forecaster.
* PatchTST-quantile: existing official PatchTST backbone with quantile head.
* Chronos-2-probabilistic: official pretrained probabilistic TSFM adapter,
  enabled only after the remote environment has the audited package/model.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from market_day_samples import MAX_HORIZON, make_market_day_samples, pad_delivery_values

ROOT = Path(__file__).resolve().parents[2]
PANEL = ROOT / "data/processed/rep_04/core_forecast_decision_panel.parquet"
OUT_ROOT = ROOT / "experiments/MODEL-01-deep-probabilistic-baseline/results/modern_probability"
CORRECTION_ROOT = OUT_ROOT / "calibrated_correction_20260918"
SEED = 20260909
LOOKBACK, HORIZON = 168, MAX_HORIZON
QUANTILES = torch.tensor([0.1, 0.5, 0.9])
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_everything() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)


def panel_hash() -> str:
    return hashlib.sha256(PANEL.read_bytes()).hexdigest()


def covariates(market: str) -> list[str]:
    return [
        f"load_da_{market}", f"wind_da_{market}", f"solar_da_{market}",
        f"net_export_{market}", "hour_sin", "hour_cos",
        f"isworkingday_{market}",
    ]


def make_samples(frame: pd.DataFrame, market: str, max_days: int | None = None):
    rows = []
    for day, hist_y, hist_x, future_x, y, target_idx in make_market_day_samples(
        frame, market, covariates(market), lookback=LOOKBACK
    ):
        padded_future, mask = pad_delivery_values(future_x)
        padded_target, _ = pad_delivery_values(y)
        rows.append((day, hist_y, hist_x, padded_future, padded_target, mask, target_idx))
        if max_days and len(rows) >= max_days:
            break
    return rows


class QuantileHead(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(256, HORIZON * 3),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        raw = self.net(z).view(-1, HORIZON, 3)
        # Enforce q10 <= q50 <= q90 structurally. This avoids promoting a
        # numerically invalid predictive distribution to the decision layer.
        q50 = raw[:, :, 1]
        q10 = q50 - torch.nn.functional.softplus(raw[:, :, 0])
        q90 = q50 + torch.nn.functional.softplus(raw[:, :, 2])
        return torch.stack([q10, q50, q90], dim=-1)


class TFTQuantile(nn.Module):
    """Compact TFT-style encoder with gated variable selection and decoder."""

    def __init__(self, n_cov: int):
        super().__init__()
        self.hist_proj = nn.Linear(1 + n_cov, 64)
        self.variable_gate = nn.Sequential(nn.Linear(64, 64), nn.Sigmoid())
        self.encoder = nn.LSTM(64, 64, batch_first=True)
        self.future_proj = nn.Linear(n_cov, 64)
        self.head = QuantileHead(64 + HORIZON * 64)

    def forward(self, hist_y, hist_x, future_x):
        h = self.hist_proj(torch.cat([hist_y.unsqueeze(-1), hist_x], dim=-1))
        h = h * self.variable_gate(h)
        _, (state, _) = self.encoder(h)
        f = torch.tanh(self.future_proj(future_x))
        return self.head(torch.cat([state[-1], f.flatten(1)], dim=1))


class ITransformerQuantile(nn.Module):
    """Inverted-variable transformer: variables are tokens, time is embedded."""

    def __init__(self, n_cov: int):
        super().__init__()
        self.n_vars = 1 + n_cov
        self.token_proj = nn.Linear(LOOKBACK, 64)
        layer = nn.TransformerEncoderLayer(
            d_model=64, nhead=4, dim_feedforward=128,
            dropout=0.1, batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=3)
        self.future_proj = nn.Linear(n_cov, 64)
        self.head = QuantileHead(self.n_vars * 64 + HORIZON * 64)

    def forward(self, hist_y, hist_x, future_x):
        seq = torch.cat([hist_y.unsqueeze(-1), hist_x], dim=-1)
        tokens = self.token_proj(seq.transpose(1, 2))
        z = self.encoder(tokens).flatten(1)
        f = torch.tanh(self.future_proj(future_x)).flatten(1)
        return self.head(torch.cat([z, f], dim=1))


def pinball(pred: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    q = QUANTILES.to(pred.device).view(1, 1, -1)
    e = y.unsqueeze(-1) - pred
    loss = torch.maximum(q * e, (q - 1.0) * e)
    valid = mask.unsqueeze(-1).to(loss.dtype)
    return (loss * valid).sum() / (valid.sum() * loss.shape[-1])


def conformal_radius(frame: pd.DataFrame, target_coverage: float = 0.8) -> float:
    scores = np.maximum(
        frame["q10_raw"].to_numpy(float) - frame["actual"].to_numpy(float),
        frame["actual"].to_numpy(float) - frame["q90_raw"].to_numpy(float),
    )
    scores = np.maximum(scores, 0.0)
    n = len(scores)
    rank = min(n - 1, int(np.ceil((n + 1) * target_coverage)) - 1)
    return float(np.partition(scores, rank)[rank])


def apply_conformal(frame: pd.DataFrame, radius: float) -> pd.DataFrame:
    calibrated = frame.copy()
    calibrated["q10"] = calibrated["q10_raw"] - radius
    calibrated["q90"] = calibrated["q90_raw"] + radius
    return calibrated


def arrays(part, y_mean, y_std, x_mean, x_std):
    hy = np.asarray([(r[1] - y_mean) / y_std for r in part], np.float32)
    hx = np.asarray([(r[2] - x_mean) / x_std for r in part], np.float32)
    fx = np.asarray([(r[3] - x_mean) / x_std for r in part], np.float32)
    yy = np.asarray([(r[4] - y_mean) / y_std for r in part], np.float32)
    mask = np.asarray([r[5] for r in part], bool)
    return hy, hx, fx, yy, mask, [r[0] for r in part], [r[6] for r in part]


def prediction_frame(model, part, y_mean, y_std, x_mean, x_std, model_name, month):
    values = arrays(part, y_mean, y_std, x_mean, x_std)
    model.eval()
    with torch.no_grad():
        pred = model(
            torch.from_numpy(values[0]).to(DEVICE),
            torch.from_numpy(values[1]).to(DEVICE),
            torch.from_numpy(values[2]).to(DEVICE),
        ).cpu().numpy()
    pred = pred * y_std + y_mean
    actual = values[3] * y_std + y_mean
    records = []
    for i, day in enumerate(values[5]):
        for hour, timestamp in enumerate(values[6][i]):
            records.append({
                "model": model_name, "date": day.date().isoformat(), "hour": hour,
                "timestamp_utc": timestamp.isoformat(),
                "actual": float(actual[i, hour]),
                "q10_raw": float(pred[i, hour, 0]),
                "q50": float(pred[i, hour, 1]),
                "q90_raw": float(pred[i, hour, 2]),
                "test_month": month.strftime("%Y-%m"),
            })
    return pd.DataFrame(records)


def fit_one(model_name: str, rows, month: pd.Timestamp, epochs: int):
    prev = month - pd.offsets.MonthBegin(1)
    train = [r for r in rows if r[0] < prev]
    val = [r for r in rows if r[0].strftime("%Y-%m") == prev.strftime("%Y-%m")]
    test = [r for r in rows if r[0].strftime("%Y-%m") == month.strftime("%Y-%m")]
    if not train or not val or not test:
        return [], [], {"month": month.strftime("%Y-%m"), "status": "blocked"}

    y_mean = float(np.mean([r[1] for r in train]))
    y_std = float(np.std([r[1] for r in train]) + 1e-6)
    x_mean = np.mean([r[2] for r in train], axis=(0, 1))
    x_std = np.std([r[2] for r in train], axis=(0, 1)) + 1e-6
    tr = arrays(train, y_mean, y_std, x_mean, x_std)
    va = arrays(val, y_mean, y_std, x_mean, x_std)
    n_cov = tr[1].shape[-1]
    model = TFTQuantile(n_cov) if model_name == "TFT-quantile" else ITransformerQuantile(n_cov)
    model.to(DEVICE)
    loader = DataLoader(
        TensorDataset(*[torch.from_numpy(x) for x in tr[:5]]),
        batch_size=64, shuffle=True,
        generator=torch.Generator().manual_seed(SEED),
        pin_memory=DEVICE.type == "cuda",
    )
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    best, best_state, stale = float("inf"), None, 0
    for epoch in range(epochs):
        model.train()
        for hy, hx, fx, yy, mask in loader:
            hy, hx, fx, yy, mask = [x.to(DEVICE, non_blocking=True) for x in (hy, hx, fx, yy, mask)]
            opt.zero_grad(set_to_none=True)
            loss = pinball(model(hy, hx, fx), yy, mask)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vp = model(
                torch.from_numpy(va[0]).to(DEVICE),
                torch.from_numpy(va[1]).to(DEVICE),
                torch.from_numpy(va[2]).to(DEVICE),
            )
            score = float(pinball(
                vp, torch.from_numpy(va[3]).to(DEVICE),
                torch.from_numpy(va[4]).to(DEVICE),
            ).cpu())
        if score < best - 1e-5:
            best, stale = score, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        if stale >= 8:
            break
    if best_state is None:
        raise RuntimeError(f"{model_name}: no valid checkpoint for {month:%Y-%m}")
    model.load_state_dict(best_state)
    validation_raw = prediction_frame(
        model, val, y_mean, y_std, x_mean, x_std, model_name, month
    )
    radius = conformal_radius(validation_raw)
    test_raw = prediction_frame(
        model, test, y_mean, y_std, x_mean, x_std, model_name, month
    )
    frame = apply_conformal(test_raw, radius)
    summary = {
        "month": month.strftime("%Y-%m"), "status": "completed",
        "n_train_days": len(train), "n_validation_days": len(val),
        "n_test_days": len(test), "best_validation_pinball": best,
        "validation_conformal_radius": radius,
        "MAE": float(np.abs(frame.actual - frame.q50).mean()),
        "RMSE": float(np.sqrt(np.mean((frame.actual - frame.q50) ** 2))),
        "PICP80": float(((frame.q10 <= frame.actual) & (frame.actual <= frame.q90)).mean()),
        "mean_interval_width": float((frame.q90 - frame.q10).mean()),
        "q_order_valid": bool((frame.q10 <= frame.q50).all() and (frame.q50 <= frame.q90).all()),
    }
    return test_raw.to_dict("records"), frame.to_dict("records"), summary


def run_model(model_name: str, smoke: bool) -> None:
    if model_name == "PatchTST-quantile":
        raise RuntimeError("Use run_patchtst_quantile_rolling.py for the existing PatchTST adapter.")
    seed_everything()
    frame = pd.read_parquet(PANEL)
    suffix = "smoke" if smoke else "rolling_2023"
    out = CORRECTION_ROOT / f"{model_name.lower().replace('-', '_')}_{suffix}"
    out.mkdir(parents=True, exist_ok=True)
    all_records, summaries = [], []
    months = pd.date_range("2023-01-01", periods=1 if smoke else 12, freq="MS")
    for market in ("FR", "ES"):
        # Keep the full chronological history even in smoke mode so that the
        # 2023 validation/test month exists; smoke reduces epochs, not sample
        # selection or the information boundary.
        rows = make_samples(frame, market, max_days=None)
        market_raw_records, market_records, market_summaries = [], [], []
        for month in months:
            raw_rec, rec, summary = fit_one(model_name, rows, month, epochs=1 if smoke else 80)
            for item in raw_rec:
                item["market"] = market
            for item in rec:
                item["market"] = market
            market_raw_records.extend(raw_rec)
            market_records.extend(rec)
            market_summaries.append({"market": market, **summary})
        pd.DataFrame(market_raw_records).to_csv(out / f"{market}_predictions.csv", index=False)
        pd.DataFrame(market_records).to_csv(
            out / f"{market}_predictions_calibrated.csv", index=False
        )
        all_records.extend(market_records)
        summaries.extend(market_summaries)
    manifest = {
        "experiment": "MODEL-01", "model": model_name,
        "run": "rolling_monthly_2023_smoke" if smoke else "rolling_monthly_2023",
        "reproduction_mode": "paper-reimplementation",
        "device": str(DEVICE), "seed": SEED, "lookback_hours": LOOKBACK,
        "maximum_delivery_periods": HORIZON,
        "delivery_periods": "23/24/25 Europe/Paris or Europe/Madrid local delivery day",
        "panel_sha256": panel_hash(),
        "input_view": "forecast_asof",
        "forbidden_inputs": [
            "target-hour actual load", "target-hour actual generation",
            "target-hour physical flow", "ERA5 target-hour reanalysis",
        ],
        "results": summaries,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["TFT-quantile", "iTransformer-quantile"], required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run_model(args.model, args.smoke)


if __name__ == "__main__":
    main()
