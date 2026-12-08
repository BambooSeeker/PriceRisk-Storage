"""Run the MODEL-02 engineering smoke for Causal-TailSHAPformer.

The smoke validates the registered tensor contract, causal masks, monotone
quantiles, finite losses, and a complete forward/backward pass. It is not a
formal forecasting result.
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

import sys

ROOT = Path(__file__).resolve().parents[2]
PANEL = ROOT / "data/processed/rep_04/core_forecast_decision_panel.parquet"
OUT = ROOT / "experiments/MODEL-02-causal-tailshapformer/results/smoke"
FORMAL_OUT = ROOT / "experiments/MODEL-02-causal-tailshapformer/results/rolling_2023_correction_20260918"
SEED = 20260910
LOOKBACK = 168
HORIZON = 25
QUANTILES = torch.tensor([0.1, 0.5, 0.9])
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
sys.path.insert(0, str(ROOT / "code" / "model_01"))
from market_day_samples import make_market_day_samples, pad_delivery_values
from differentiable_battery import battery_decision_loss
FORBIDDEN = (
    "target-hour actual load",
    "target-hour actual generation",
    "target-hour physical flow",
    "target-hour settlement price",
    "ERA5 target-hour reanalysis",
)


def seed_everything() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def feature_names(market: str) -> list[str]:
    return [
        f"load_da_{market}",
        f"wind_da_{market}",
        f"solar_da_{market}",
        f"net_export_{market}",
        f"residual_load_forecast_{market}",
        "hour_sin",
        "hour_cos",
        f"isworkingday_{market}",
    ]


def causal_variable_mask(n_features: int) -> torch.Tensor:
    """Return a feature-token attention mask; True entries are blocked."""
    # Token 0 is historical price. The remaining tokens follow feature_names.
    allowed = np.eye(n_features, dtype=bool)
    price, load, wind, solar, exchange, residual = range(6)
    allowed[price, [price, exchange, residual]] = True
    allowed[residual, [load, wind, solar]] = True
    allowed[exchange, [residual, load, wind, solar]] = True
    allowed[load, [load, wind, solar]] = True
    allowed[wind, [wind, solar]] = True
    allowed[solar, [solar]] = True
    # Calendar tokens can inform all downstream variables but do not receive
    # information from the price token.
    allowed[6:, :] = False
    allowed[:, 6:] = True
    blocked = ~allowed
    return torch.from_numpy(blocked)


class MonotoneQuantileHead(nn.Module):
    def __init__(self, in_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.GELU(),
            nn.Linear(128, HORIZON * 3),
        )

    def forward(self, representation: torch.Tensor) -> torch.Tensor:
        raw = self.net(representation).view(-1, HORIZON, 3)
        q50 = raw[..., 1]
        q10 = q50 - torch.nn.functional.softplus(raw[..., 0])
        q90 = q50 + torch.nn.functional.softplus(raw[..., 2])
        return torch.stack((q10, q50, q90), dim=-1)


class CausalTailSHAPformer(nn.Module):
    def __init__(
        self,
        n_covariates: int,
        hidden: int = 64,
        use_variable_mask: bool = True,
    ) -> None:
        super().__init__()
        self.n_variables = 1 + n_covariates
        self.hidden = hidden
        self.variable_projection = nn.Linear(LOOKBACK, hidden)
        self.variable_attention = nn.MultiheadAttention(
            hidden, num_heads=4, dropout=0.1, batch_first=True
        )
        self.variable_norm = nn.LayerNorm(hidden)
        self.temporal_projection = nn.Linear(self.n_variables, hidden)
        temporal_layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=4,
            dim_feedforward=128,
            dropout=0.1,
            batch_first=True,
            norm_first=True,
        )
        self.temporal_encoder = nn.TransformerEncoder(temporal_layer, num_layers=3)
        self.future_projection = nn.Linear(n_covariates, hidden)
        self.head = MonotoneQuantileHead(hidden + HORIZON * hidden)
        self.use_variable_mask = use_variable_mask
        self.register_buffer(
            "variable_mask", causal_variable_mask(self.n_variables), persistent=False
        )

    def forward(
        self,
        historical_price: torch.Tensor,
        historical_covariates: torch.Tensor,
        future_covariates: torch.Tensor,
    ) -> torch.Tensor:
        historical = torch.cat(
            (historical_price.unsqueeze(-1), historical_covariates), dim=-1
        )
        variable_tokens = self.variable_projection(historical.transpose(1, 2))
        attended, _ = self.variable_attention(
            variable_tokens,
            variable_tokens,
            variable_tokens,
            attn_mask=self.variable_mask if self.use_variable_mask else None,
        )
        variable_tokens = self.variable_norm(variable_tokens + attended)
        # Retain the full historical sequence after variable interaction.
        # The previous revision averaged variable tokens and repeated one
        # vector over time, which erased all temporal variation.
        variable_gate = torch.sigmoid(variable_tokens.mean(dim=-1)).unsqueeze(1)
        temporal = self.temporal_projection(historical * variable_gate)
        temporal_mask = torch.triu(
            torch.ones(LOOKBACK, LOOKBACK, device=temporal.device, dtype=torch.bool),
            diagonal=1,
        )
        temporal = self.temporal_encoder(temporal, mask=temporal_mask)[:, -1]
        future = torch.tanh(self.future_projection(future_covariates)).flatten(1)
        return self.head(torch.cat((temporal, future), dim=-1))


def pinball(
    prediction: torch.Tensor,
    target: torch.Tensor,
    weights: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    quantiles = QUANTILES.to(prediction.device).view(1, 1, -1)
    error = target.unsqueeze(-1) - prediction
    loss = torch.maximum(quantiles * error, (quantiles - 1.0) * error)
    weighted = loss * weights.unsqueeze(-1)
    if mask is None:
        return weighted.mean()
    valid = mask.unsqueeze(-1).to(weighted.dtype)
    return (weighted * valid).sum() / (valid.sum() * weighted.shape[-1])


def collect_samples(frame: pd.DataFrame, market: str, count: int = 32):
    samples = []
    raw = make_market_day_samples(
        frame, market, feature_names(market), start_date="2023-01-01",
        end_date="2023-04-30", lookback=LOOKBACK,
    )
    for _, hist_y, hist_x, future_x, target, target_index in raw:
        padded_future, mask = pad_delivery_values(future_x)
        padded_target, _ = pad_delivery_values(target)
        samples.append((hist_y, hist_x, padded_future, padded_target, mask, target_index))
        if len(samples) >= count:
            break
    if len(samples) < count:
        raise RuntimeError(f"{market}: only {len(samples)} smoke samples available")
    return samples


def collect_rolling_samples(frame: pd.DataFrame, market: str):
    samples = []
    for day, hist_y, hist_x, future_x, target, target_index in make_market_day_samples(
        frame, market, feature_names(market), lookback=LOOKBACK
    ):
        padded_future, mask = pad_delivery_values(future_x)
        padded_target, _ = pad_delivery_values(target)
        samples.append((day, hist_y, hist_x, padded_future, padded_target, mask, target_index))
    return samples


def to_arrays(samples, y_mean, y_std, x_mean, x_std):
    hy = np.asarray([(item[1] - y_mean) / y_std for item in samples], dtype=np.float32)
    hx = np.asarray([(item[2] - x_mean) / x_std for item in samples], dtype=np.float32)
    fx = np.asarray([(item[3] - x_mean) / x_std for item in samples], dtype=np.float32)
    yy = np.asarray([(item[4] - y_mean) / y_std for item in samples], dtype=np.float32)
    masks = np.asarray([item[5] for item in samples], dtype=bool)
    days = [item[0] for item in samples]
    timestamps = [item[6] for item in samples]
    return hy, hx, fx, yy, masks, days, timestamps


def evaluate_metrics(frame: pd.DataFrame) -> dict[str, float | bool]:
    return {
        "MAE": float(np.abs(frame["actual"] - frame["q50"]).mean()),
        "RMSE": float(np.sqrt(np.mean((frame["actual"] - frame["q50"]) ** 2))),
        "PICP80": float(((frame["q10"] <= frame["actual"]) & (frame["actual"] <= frame["q90"])).mean()),
        "mean_interval_width": float((frame["q90"] - frame["q10"]).mean()),
        "pinball_q10_q50_q90": float(
            np.mean([
                np.maximum(q * (frame["actual"] - frame[name]), (q - 1.0) * (frame["actual"] - frame[name]))
                for q, name in ((0.1, "q10"), (0.5, "q50"), (0.9, "q90"))
            ])
        ),
        "q_order_valid": bool((frame["q10"] <= frame["q50"]).all() and (frame["q50"] <= frame["q90"]).all()),
    }


def predict_frame(model, arrays, y_mean, y_std, market: str, month: pd.Timestamp) -> pd.DataFrame:
    model.eval()
    hy, hx, fx, yy, masks, days, timestamps = arrays
    predictions = []
    with torch.no_grad():
        for start in range(0, len(days), 256):
            pred = model(
                torch.from_numpy(hy[start:start + 256]).to(DEVICE),
                torch.from_numpy(hx[start:start + 256]).to(DEVICE),
                torch.from_numpy(fx[start:start + 256]).to(DEVICE),
            ).cpu().numpy()
            predictions.append(pred)
    pred = np.concatenate(predictions, axis=0) * y_std + y_mean
    actual = yy * y_std + y_mean
    records = []
    for i, day in enumerate(days):
        for hour, timestamp in enumerate(timestamps[i]):
            records.append({
                "market": market,
                "model": "Causal-TailSHAPformer",
                "date": day.date().isoformat(),
                "hour": hour,
                "timestamp_utc": timestamp.isoformat(),
                "actual": float(actual[i, hour]),
                "q10_raw": float(pred[i, hour, 0]),
                "q50": float(pred[i, hour, 1]),
                "q90_raw": float(pred[i, hour, 2]),
                "test_month": month.strftime("%Y-%m"),
            })
    return pd.DataFrame(records)


def calibrate(raw: pd.DataFrame, radius: float | None = None) -> tuple[pd.DataFrame, float]:
    frame = raw.copy()
    if radius is None:
        miss = np.maximum(frame["q10_raw"] - frame["actual"], frame["actual"] - frame["q90_raw"])
        radius = float(np.quantile(np.maximum(miss, 0.0), 0.8, method="higher"))
    frame["q10"] = frame["q10_raw"] - radius
    frame["q90"] = frame["q90_raw"] + radius
    return frame, radius


def fit_month(
    market: str,
    samples,
    month: pd.Timestamp,
    epochs: int,
    use_variable_mask: bool = True,
    use_tail_loss: bool = True,
    use_calibration: bool = True,
    use_decision_loss: bool = True,
    checkpoint_path: Path | None = None,
) -> tuple[pd.DataFrame, dict]:
    validation_month = month - pd.offsets.MonthBegin(1)
    train = [item for item in samples if item[0] < validation_month]
    validation = [item for item in samples if item[0].strftime("%Y-%m") == validation_month.strftime("%Y-%m")]
    test = [item for item in samples if item[0].strftime("%Y-%m") == month.strftime("%Y-%m")]
    if not train or not validation or not test:
        raise RuntimeError(f"{market} {month:%Y-%m}: missing rolling split")
    y_mean = float(np.mean([item[1] for item in train]))
    y_std = float(np.std([item[1] for item in train]) + 1e-6)
    x_mean = np.mean([item[2] for item in train], axis=(0, 1))
    x_std = np.std([item[2] for item in train], axis=(0, 1)) + 1e-6
    train_arrays = to_arrays(train, y_mean, y_std, x_mean, x_std)
    validation_arrays = to_arrays(validation, y_mean, y_std, x_mean, x_std)
    test_arrays = to_arrays(test, y_mean, y_std, x_mean, x_std)
    model = CausalTailSHAPformer(
        train_arrays[1].shape[-1], use_variable_mask=use_variable_mask
    ).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    loader = DataLoader(
        TensorDataset(*[torch.from_numpy(x) for x in train_arrays[:5]]),
        batch_size=64,
        shuffle=True,
        generator=torch.Generator().manual_seed(SEED),
        pin_memory=DEVICE.type == "cuda",
    )
    tail_threshold = torch.quantile(torch.abs(torch.from_numpy(train_arrays[3])), 0.90).to(DEVICE)
    decision_weight = 0.02
    decision_finetune_lr = 2e-4
    pretrain_epochs = min(20, max(1, epochs // 2)) if use_decision_loss else epochs
    best_loss, best_state, stale = float("inf"), None, 0
    for epoch in range(epochs):
        decision_active = use_decision_loss and epoch >= pretrain_epochs
        if use_decision_loss and epoch == pretrain_epochs:
            if best_state is None:
                raise RuntimeError(f"{market} {month:%Y-%m}: no pretraining checkpoint")
            model.load_state_dict(best_state)
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=decision_finetune_lr, weight_decay=1e-4
            )
            best_loss, best_state, stale = float("inf"), None, 0
        model.train()
        for hy, hx, fx, yy, mask in loader:
            hy, hx, fx, yy, mask = [item.to(DEVICE, non_blocking=True) for item in (hy, hx, fx, yy, mask)]
            pred = model(hy, hx, fx)
            weights = torch.ones_like(yy)
            if use_tail_loss:
                weights = weights + (torch.abs(yy) >= tail_threshold).float() + (yy < 0).float()
            loss = pinball(pred, yy, weights, mask)
            if decision_active:
                loss = loss + decision_weight * battery_decision_loss(
                    pred[..., 1].double(), yy.double(), mask,
                    degradation_cost=5.0 / y_std,
                    regularization=1e-2,
                )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            vy = torch.from_numpy(validation_arrays[0]).to(DEVICE)
            vx = torch.from_numpy(validation_arrays[1]).to(DEVICE)
            vf = torch.from_numpy(validation_arrays[2]).to(DEVICE)
            vt = torch.from_numpy(validation_arrays[3]).to(DEVICE)
            vm = torch.from_numpy(validation_arrays[4]).to(DEVICE)
            vp = model(vy, vx, vf)
            vw = torch.ones_like(vt)
            if use_tail_loss:
                vw = vw + (torch.abs(vt) >= tail_threshold).float() + (vt < 0).float()
            val_loss = pinball(vp, vt, vw, vm)
            if decision_active:
                val_loss = val_loss + decision_weight * battery_decision_loss(
                    vp[..., 1].double(), vt.double(), vm,
                    degradation_cost=5.0 / y_std,
                    regularization=1e-2,
                )
            val_loss = float(val_loss.cpu())
        if val_loss < best_loss - 1e-5:
            best_loss = val_loss
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
        if stale >= 8 and (not use_decision_loss or decision_active):
            break
    if best_state is None:
        raise RuntimeError(f"{market} {month:%Y-%m}: no checkpoint")
    model.load_state_dict(best_state)
    validation_raw = predict_frame(model, validation_arrays, y_mean, y_std, market, month)
    validation_calibrated, radius = calibrate(validation_raw) if use_calibration else (
        validation_raw.rename(columns={"q10_raw": "q10", "q90_raw": "q90"}).copy(),
        None,
    )
    test_raw = predict_frame(model, test_arrays, y_mean, y_std, market, month)
    test_calibrated, _ = (
        calibrate(test_raw, radius)
        if use_calibration
        else (test_raw.rename(columns={"q10_raw": "q10", "q90_raw": "q90"}).copy(), None)
    )
    checkpoint_hash = None
    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        validation_raw.to_csv(checkpoint_path.parent / "validation_predictions_raw.csv", index=False)
        test_raw.to_csv(checkpoint_path.parent / "test_predictions_raw.csv", index=False)
        torch.save({
            "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
            "market": market,
            "test_month": month.strftime("%Y-%m"),
            "feature_names": feature_names(market),
            "y_mean": y_mean,
            "y_std": y_std,
            "x_mean": np.asarray(x_mean, dtype=np.float64),
            "x_std": np.asarray(x_std, dtype=np.float64),
            "validation_radius": radius,
            "use_variable_mask": use_variable_mask,
            "use_tail_loss": use_tail_loss,
            "use_calibration": use_calibration,
            "use_decision_loss": use_decision_loss,
            "seed": SEED,
        }, checkpoint_path)
        checkpoint_hash = sha256(checkpoint_path)
    summary = {
        "market": market,
        "test_month": month.strftime("%Y-%m"),
        "train_days": len(train),
        "validation_days": len(validation),
        "test_days": len(test),
        "best_validation_loss": best_loss,
        "epochs_run": epoch + 1,
        "validation_radius": radius,
        "use_tail_loss": use_tail_loss,
        "use_calibration": use_calibration,
        "use_decision_loss": use_decision_loss,
        "forecast_pretrain_epochs": pretrain_epochs if use_decision_loss else None,
        "decision_finetune_weight": decision_weight if use_decision_loss else 0.0,
        "decision_finetune_learning_rate": decision_finetune_lr if use_decision_loss else None,
        "validation_calibrated": evaluate_metrics(validation_calibrated),
        "test_raw": evaluate_metrics(test_raw.rename(columns={"q10_raw": "q10", "q90_raw": "q90"})),
        "test_calibrated": evaluate_metrics(test_calibrated),
        "checkpoint": str(checkpoint_path) if checkpoint_path is not None else None,
        "checkpoint_sha256": checkpoint_hash,
    }
    if not summary["test_calibrated"]["q_order_valid"]:
        raise AssertionError(f"{market} {month:%Y-%m}: quantile order failed")
    return test_calibrated, summary


def run_formal(
    markets: list[str],
    start_month: str,
    end_month: str,
    epochs: int,
    use_variable_mask: bool = True,
    use_tail_loss: bool = True,
    use_calibration: bool = True,
    use_decision_loss: bool = True,
    output_dir: Path = FORMAL_OUT,
    experiment_id: str = "MODEL-02",
    model_name: str | None = None,
    save_checkpoints: bool = False,
) -> None:
    seed_everything()
    frame = pd.read_parquet(PANEL)
    output_dir.mkdir(parents=True, exist_ok=True)
    all_summaries = []
    for market in markets:
        samples = collect_rolling_samples(frame, market)
        market_frames = []
        for month in pd.date_range(start_month, end_month, freq="MS"):
            month_frame, summary = fit_month(
                market,
                samples,
                month,
                epochs,
                use_variable_mask=use_variable_mask,
                use_tail_loss=use_tail_loss,
                use_calibration=use_calibration,
                use_decision_loss=use_decision_loss,
                checkpoint_path=(
                    output_dir / market / month.strftime("%Y-%m") / "model_checkpoint.pt"
                    if save_checkpoints else None
                ),
            )
            month_dir = output_dir / market / month.strftime("%Y-%m")
            month_dir.mkdir(parents=True, exist_ok=True)
            month_frame.to_csv(month_dir / "test_predictions_calibrated.csv", index=False)
            (month_dir / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
            market_frames.append(month_frame)
            all_summaries.append(summary)
            print(json.dumps(summary), flush=True)
        combined = pd.concat(market_frames, ignore_index=True)
        combined.to_csv(output_dir / f"{market}_predictions_calibrated.csv", index=False)
    manifest = {
        "experiment": experiment_id,
        "model": model_name or "Causal-TailSHAPformer",
        "run": "rolling_2023",
        "status_at_run": "completed",
        "markets": markets,
        "seed": SEED,
        "panel_sha256": sha256(PANEL),
        "input_view": "forecast_asof",
        "use_variable_mask": use_variable_mask,
        "use_tail_loss": use_tail_loss,
        "use_calibration": use_calibration,
        "use_decision_loss": use_decision_loss,
        "checkpoints_saved": save_checkpoints,
        "forbidden_inputs": list(FORBIDDEN),
        "summaries": all_summaries,
        "device": str(DEVICE),
        "torch_version": torch.__version__,
        "code_sha256": sha256(Path(__file__)),
    }
    (output_dir / f"{experiment_id}_rolling_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--markets", nargs="+", default=["FR", "ES"])
    parser.add_argument("--start-month", default="2023-01")
    parser.add_argument("--end-month", default="2023-12")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--remove-causal-mask", action="store_true")
    parser.add_argument("--remove-tail-loss", action="store_true")
    parser.add_argument("--remove-calibration", action="store_true")
    parser.add_argument("--remove-decision-loss", action="store_true")
    parser.add_argument("--decision-loss", action="store_true")
    parser.add_argument("--save-checkpoints", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if not args.smoke:
        if sum((args.remove_causal_mask, args.remove_tail_loss, args.remove_calibration, args.remove_decision_loss)) > 1:
            raise ValueError("Only one ablation flag may be active in a registered run.")
        experiment_id = "MODEL-02"
        model_name = "Causal-TailSHAPformer"
        output_dir = FORMAL_OUT
        if args.remove_causal_mask:
            experiment_id = "ABL-01"
            model_name = "Causal-TailSHAPformer-no-causal-mask"
            output_dir = ROOT / "experiments/ABL-01-remove-causal-mask/results/rolling_2023_correction_20260918"
        if args.remove_tail_loss:
            experiment_id = "ABL-02"
            model_name = "Causal-TailSHAPformer-no-tail-loss"
            output_dir = ROOT / "experiments/ABL-02-remove-tail-loss/results/rolling_2023_correction_20260918"
        if args.remove_calibration:
            experiment_id = "ABL-03"
            model_name = "Causal-TailSHAPformer-no-calibration"
            output_dir = ROOT / "experiments/ABL-03-remove-calibration/results/rolling_2023_correction_20260918"
        if args.remove_decision_loss:
            experiment_id = "ABL-04"
            model_name = "Causal-TailSHAPformer-no-decision-loss"
            output_dir = ROOT / "experiments/ABL-04-remove-decision-loss/results/rolling_2023_correction_20260918"
        run_formal(
            args.markets,
            args.start_month,
            args.end_month,
            args.epochs,
            use_variable_mask=not args.remove_causal_mask,
            use_tail_loss=not args.remove_tail_loss,
            use_calibration=not args.remove_calibration,
            use_decision_loss=args.decision_loss and not args.remove_decision_loss,
            output_dir=args.output_dir or output_dir,
            experiment_id=experiment_id,
            model_name=model_name,
            save_checkpoints=args.save_checkpoints,
        )
        return
    seed_everything()
    frame = pd.read_parquet(PANEL)
    samples = collect_samples(frame, "FR")
    hist_y = np.asarray([item[0] for item in samples], dtype=np.float32)
    hist_x = np.asarray([item[1] for item in samples], dtype=np.float32)
    future_x = np.asarray([item[2] for item in samples], dtype=np.float32)
    target = np.asarray([item[3] for item in samples], dtype=np.float32)
    target_mask = np.asarray([item[4] for item in samples], dtype=bool)
    y_mean, y_std = hist_y.mean(), hist_y.std() + 1e-6
    x_mean, x_std = hist_x.mean(axis=(0, 1)), hist_x.std(axis=(0, 1)) + 1e-6
    hy = torch.from_numpy((hist_y - y_mean) / y_std).to(DEVICE)
    hx = torch.from_numpy((hist_x - x_mean) / x_std).to(DEVICE)
    fx = torch.from_numpy((future_x - x_mean) / x_std).to(DEVICE)
    yy = torch.from_numpy((target - y_mean) / y_std).to(DEVICE)
    valid_mask = torch.from_numpy(target_mask).to(DEVICE)
    model = CausalTailSHAPformer(
        hx.shape[-1], use_variable_mask=not args.remove_causal_mask
    ).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3)
    model.train()
    prediction = model(hy, hx, fx)
    tail_threshold = torch.quantile(torch.abs(yy), 0.90)
    weights = torch.ones_like(yy)
    if not args.remove_tail_loss:
        weights = weights + (torch.abs(yy) >= tail_threshold).float()
        weights = weights + 1.0 * (yy < 0).float()
    loss_forecast = pinball(prediction, yy, weights, valid_mask)
    loss_decision = battery_decision_loss(
        prediction[..., 1].double(), yy.double(), valid_mask,
        degradation_cost=5.0 / float(y_std),
    )
    loss = loss_forecast + loss_decision * 0.1 if not args.remove_decision_loss else loss_forecast
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    finite_gradients = all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    q10, q50, q90 = prediction.detach().unbind(dim=-1)
    mask = model.variable_mask.detach().cpu().numpy()
    result = {
        "experiment": "ABL-02"
        if args.remove_tail_loss
        else ("ABL-01" if args.remove_causal_mask else "MODEL-02"),
        "model": "Causal-TailSHAPformer-no-tail-loss"
        if args.remove_tail_loss
        else (
            "Causal-TailSHAPformer"
            if not args.remove_causal_mask
            else "Causal-TailSHAPformer-no-causal-mask"
        ),
        "run": "smoke",
        "status": "passed",
        "device": str(DEVICE),
        "seed": SEED,
        "panel_sha256": sha256(PANEL),
        "sample_count": len(samples),
        "input_shapes": {
            "historical_price": list(hy.shape),
            "historical_covariates": list(hx.shape),
            "future_covariates": list(fx.shape),
            "target": list(yy.shape),
            "prediction": list(prediction.shape),
        },
        "causal_variable_mask_shape": list(mask.shape),
        "causal_variable_mask_blocked_fraction": float(mask.mean()),
        "use_variable_mask": not args.remove_causal_mask,
        "use_tail_loss": not args.remove_tail_loss,
        "use_decision_loss": not args.remove_decision_loss,
        "loss_forecast": float(loss_forecast.detach().cpu()),
        "loss_differentiable_battery": float(loss_decision.detach().cpu()),
        "loss_total": float(loss.detach().cpu()),
        "finite_gradients": bool(finite_gradients),
        "quantile_order_valid": bool(
            (q10 <= q50).all().item() and (q50 <= q90).all().item()
        ),
        "forbidden_inputs": list(FORBIDDEN),
        "input_view": "forecast_asof",
        "smoke_is_formal_result": False,
        "torch_version": torch.__version__,
    }
    if not result["finite_gradients"] or not result["quantile_order_valid"]:
        raise AssertionError(json.dumps(result, indent=2))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "MODEL-02_smoke_manifest.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
