"""MODEL-01 PatchTST quantile extension under the locked monthly rolling split.

The only target-day covariates are archived day-ahead forecast products and
calendar fields. Actual load/generation/physical flow and ERA5 reanalysis are
not used in this prospective view.
"""
from pathlib import Path
import argparse
import hashlib, json, random
import os
import time
os.environ.setdefault("USE_TF", "0")
import numpy as np, pandas as pd, torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from transformers import PatchTSTConfig, PatchTSTModel
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

from market_day_samples import MAX_HORIZON, make_market_day_samples, pad_delivery_values

ROOT = Path(__file__).resolve().parents[2]
PANEL = ROOT / "data/processed/rep_04/core_forecast_decision_panel.parquet"
OUT = ROOT / "experiments/MODEL-01-deep-probabilistic-baseline/results/patchtst_scale_repair_20261023"
LOOKBACK, HORIZON = 168, MAX_HORIZON
QUANTILES = np.array([0.1, 0.5, 0.9], dtype=np.float32)
SEED = 20260909
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def make_samples(frame, market):
    cov = [f"load_da_{market}", f"wind_da_{market}", f"solar_da_{market}",
           f"net_export_{market}", "hour_sin", "hour_cos", f"isworkingday_{market}"]
    rows = []
    for day, x, _, c, y, timestamps in make_market_day_samples(frame, market, cov, lookback=LOOKBACK):
        c_pad, mask = pad_delivery_values(c)
        y_pad, _ = pad_delivery_values(y)
        rows.append((day, x, c_pad, y_pad, mask, timestamps))
    return rows

class PatchTSTFutureQuantile(nn.Module):
    def __init__(self, input_to_target_scale=1.0, input_to_target_offset=0.0):
        super().__init__()
        cfg = PatchTSTConfig(num_input_channels=1, context_length=LOOKBACK,
            patch_length=24, patch_stride=12, d_model=64, num_hidden_layers=3,
            num_attention_heads=4, ffn_dim=128, prediction_length=HORIZON,
            scaling="std")
        self.backbone = PatchTSTModel(cfg)
        self.head = nn.Sequential(nn.Linear(64 + HORIZON * 7, 128), nn.GELU(),
                                  nn.Dropout(0.1), nn.Linear(128, HORIZON * 3))
        if input_to_target_scale <= 0:
            raise ValueError("Input-to-target scale must be positive")
        self.register_buffer("input_to_target_scale", torch.tensor(float(input_to_target_scale)))
        self.register_buffer("input_to_target_offset", torch.tensor(float(input_to_target_offset)))
    def forward(self, x, cov):
        encoded = self.backbone(past_values=x.unsqueeze(-1))
        z = encoded.last_hidden_state
        z = z.mean(dim=2).squeeze(1)
        raw = self.head(torch.cat([z, cov.flatten(1)], dim=1)).view(-1, HORIZON, 3)
        q50 = raw[..., 1]
        local = torch.stack((q50 - torch.nn.functional.softplus(raw[..., 0]), q50,
                             q50 + torch.nn.functional.softplus(raw[..., 2])), dim=-1)
        # The backbone standardises each history window. Restore that window's
        # units before converting the global input scale to the target scale.
        restored = local * encoded.scale.reshape(-1, 1, 1) + encoded.loc.reshape(-1, 1, 1)
        return restored*self.input_to_target_scale + self.input_to_target_offset

def pinball(pred, y, mask):
    q = torch.tensor(QUANTILES, dtype=y.dtype, device=y.device)
    e = y[:, :, None] - pred
    loss = torch.maximum(q * e, (q - 1) * e)
    valid = mask[:, :, None].to(loss.dtype)
    return (loss * valid).sum() / (valid.sum() * 3)

def arrays(part, xm, xs, cm, cs, ym, ys):
    return (np.asarray([(r[1]-xm)/xs for r in part], np.float32),
            np.asarray([(r[2]-cm)/cs for r in part], np.float32),
            np.asarray([(r[3]-ym)/ys for r in part], np.float32),
            np.asarray([r[4] for r in part], bool),
            [r[0] for r in part], [r[5] for r in part])

def fit_month(rows, month, market):
    prev = month - pd.offsets.MonthBegin(1)
    train = [r for r in rows if r[0] < prev]
    val = [r for r in rows if r[0].to_period("M") == prev.to_period("M")]
    test = [r for r in rows if r[0].to_period("M") == month.to_period("M")]
    if len(train) < 100 or not val or not test:
        return [], {"month": month.date().isoformat(), "status": "blocked", "n_train": len(train), "n_val": len(val), "n_test": len(test)}
    xm, xs = np.mean([r[1] for r in train]), np.std([r[1] for r in train]) + 1e-6
    cm, cs = np.mean([r[2] for r in train], axis=(0, 1)), np.std([r[2] for r in train], axis=(0, 1)) + 1e-6
    ym, ys = float(np.min([r[3].min() for r in train])), np.std([r[3] for r in train]) + 1e-6
    tr, va, te = arrays(train, xm, xs, cm, cs, ym, ys), arrays(val, xm, xs, cm, cs, ym, ys), arrays(test, xm, xs, cm, cs, ym, ys)
    model = PatchTSTFutureQuantile(xs/ys, (xm-ym)/ys).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    ds = TensorDataset(torch.from_numpy(tr[0]), torch.from_numpy(tr[1]), torch.from_numpy(tr[2]), torch.from_numpy(tr[3]))
    loader = DataLoader(ds, batch_size=128, shuffle=True, pin_memory=DEVICE.type == "cuda",
                        generator=torch.Generator().manual_seed(SEED))
    best, state, stale, epochs = float("inf"), None, 0, 0
    vx, vc, vy, vm = (torch.from_numpy(a).to(DEVICE) for a in (va[0], va[1], va[2], va[3]))
    for ep in range(100):
        model.train()
        for x, cov, y, mask in loader:
            x, cov, y, mask = x.to(DEVICE, non_blocking=True), cov.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True), mask.to(DEVICE, non_blocking=True)
            opt.zero_grad(set_to_none=True); loss = pinball(model(x, cov), y, mask); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad(): vp = model(vx, vc).cpu().numpy()
        score = float(pinball(torch.from_numpy(vp).to(DEVICE), vy, vm).cpu())
        if score < best - 1e-4:
            best, stale, state = score, 0, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else: stale += 1
        epochs = ep + 1
        if stale >= 12: break
    model.load_state_dict(state); model.eval()
    tx, tc = torch.from_numpy(te[0]).to(DEVICE), torch.from_numpy(te[1]).to(DEVICE)
    with torch.no_grad():
        pred = model(tx, tc).cpu().numpy()
        vp = model(vx, vc).cpu().numpy()
    actual, pred = te[2] * ys + ym, pred * ys + ym
    val_pred = vp * ys + ym
    val_actual = va[2] * ys + ym
    valid_val = va[3]
    scores = np.maximum(val_pred[..., 0] - val_actual, val_actual - val_pred[..., 2])[valid_val]
    scores = np.maximum(scores, 0.0)
    rank = min(len(scores) - 1, int(np.ceil((len(scores) + 1) * 0.8)) - 1)
    radius = float(np.partition(scores, rank)[rank])
    records = []
    folder = OUT / market / month.strftime("%Y-%m")
    folder.mkdir(parents=True, exist_ok=True)
    validation_records = []
    for i, d in enumerate(va[4]):
        for h, timestamp in enumerate(va[5][i]):
            validation_records.append(dict(date=d.date().isoformat(), hour=h,
                timestamp_utc=timestamp.isoformat(), actual=float(val_actual[i, h]),
                q10_raw=float(val_pred[i, h, 0]), q50=float(val_pred[i, h, 1]),
                q90_raw=float(val_pred[i, h, 2])))
    pd.DataFrame(validation_records).to_csv(folder / "validation_raw.csv", index=False)
    torch.save(dict(state_dict=model.state_dict(), input_to_target_scale=float(xs/ys),
                    input_to_target_offset=float((xm-ym)/ys)), folder / "model_checkpoint.pt")
    for i, d in enumerate(te[4]):
        for h, timestamp in enumerate(te[5][i]):
            records.append((d, h, timestamp, float(actual[i, h]), float(pred[i, h, 0] - radius),
                            float(pred[i, h, 1]), float(pred[i, h, 2] + radius)))
    info = {"month": month.date().isoformat(), "status": "completed", "n_train": len(train), "n_validation": len(val), "n_test": len(test), "epochs": epochs, "best_val_pinball_scaled": best, "validation_conformal_radius": radius,
            "input_mean": float(xm), "input_sd": float(xs), "target_offset": float(ym), "target_sd": float(ys),
            "checkpoint_sha256": hashlib.sha256((folder / "model_checkpoint.pt").read_bytes()).hexdigest()}
    (folder / "manifest.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return records, info

def main():
    global OUT
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--markets", nargs="+", choices=["FR", "ES"], default=["FR", "ES"])
    parser.add_argument("--end-month", default="2023-12")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    OUT = args.output
    if OUT.exists():
        raise FileExistsError("Use a new directory for the scale-repaired baseline")
    (OUT / "figures").mkdir(parents=True)
    torch.set_num_threads(args.threads)
    started = time.monotonic()
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)
    df = pd.read_parquet(PANEL); manifest = {"experiment": "MODEL-01", "model": "PatchTST-quantile", "run": "rolling_monthly_2023", "reproduction_mode": "hybrid-reimplementation-extension", "device": str(DEVICE), "seed": SEED, "lookback_hours": LOOKBACK, "maximum_delivery_periods": HORIZON, "delivery_periods": "23/24/25 local-market periods", "features": ["price_da_history_168h", "load_da", "wind_da", "solar_da", "scheduled_net_export", "hour_sin", "hour_cos", "isworkingday"], "forbidden": ["load_actual", "generation_actual", "physical_flow_actual", "ERA5_target_hour_reanalysis"], "panel_sha256": hashlib.sha256(PANEL.read_bytes()).hexdigest(), "markets": {}, "split": "each 2023 calendar month test; immediately previous month validation; train ends before validation", "interval_calibration": "validation-only symmetric conformal expansion to 0.80 target coverage"}
    manifest.update(status="running", scale_repair="restore backbone loc/scale, then convert global input units to target units", source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    pre_repair_source_sha256="2ac3667264202ba05f0f65dcf1f163f70a6573f5b4008a66e3f0faf522d7d08c", torch_version=torch.__version__, transformers_version=__import__("transformers").__version__,
                    numpy_version=np.__version__, training_epochs_cap=100, patience=12, learning_rate=.002,
                    comparison="same forecast task, architecture and training-budget cap; repaired unit restoration; new refit", historical_mae_gap_causation="not identified by the current-source probe")
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for market in args.markets:
        rows = make_samples(df, market); all_records = []; month_manifest = []
        for month in pd.date_range("2023-01-01", args.end_month, freq="MS"):
            month_started = time.monotonic()
            rec, info = fit_month(rows, month, market); all_records.extend(rec); month_manifest.append(info); print(market, month.date(), len(rec), round(time.monotonic()-month_started, 2), flush=True)
        out = pd.DataFrame([{"market": market, "date": d.date().isoformat(), "hour": h, "timestamp_utc": t.isoformat(), "actual": a, "q10": lo, "q50": med, "q90": hi} for d, h, t, a, lo, med, hi in all_records])
        out.to_csv(OUT / f"{market}_predictions_calibrated.csv", index=False)
        if len(out):
            err = out.actual - out.q50
            daily = out.assign(abs_err=np.abs(err)).groupby("date").abs_err.mean().sort_values()
            picks = {"ordinary": daily.index[len(daily)//2], "worst": daily.index[-1]}
            figures = []
            for label, start_date in picks.items():
                dates = daily.index[daily.index.get_loc(start_date):daily.index.get_loc(start_date)+7]
                z = out[out.date.isin(dates)].sort_values(["date", "hour"]); xx = np.arange(len(z))
                fig, ax = plt.subplots(figsize=(12, 3.6)); ax.fill_between(xx, z.q10, z.q90, color="#56B4E9", alpha=.25, label="q10-q90"); ax.plot(xx, z.actual, color="#264653", lw=1.2, label="Actual"); ax.plot(xx, z.q50, "--", color="#D55E00", lw=1.1, label="PatchTST q50"); ax.set(xlabel="hour (UTC)", ylabel="EUR/MWh", title=f"{market} PatchTST rolling | {start_date} | {label} 7 days"); ax.legend(ncol=3); fig.tight_layout(); stem = OUT / "figures" / f"{market}_patchtst_rolling_{label}_7d"; fig.savefig(stem.with_suffix(".png"), dpi=300); fig.savefig(stem.with_suffix(".pdf")); plt.close(fig); figures.extend([str(stem.with_suffix(".png")), str(stem.with_suffix(".pdf"))])
            manifest["markets"][market] = {"n_rows": len(out), "n_days": int(out.date.nunique()), "MAE": float(np.abs(err).mean()), "RMSE": float(np.sqrt(np.mean(err**2))), "MAPE_eps1": float(np.mean(np.abs(err)/(np.abs(out.actual)+1))*100), "PICP80": float(((out.q10 <= out.actual) & (out.actual <= out.q90)).mean()), "mean_interval_width": float((out.q90-out.q10).mean()), "figures": figures, "months": month_manifest}
        (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    manifest.update(status="completed", elapsed_seconds=time.monotonic()-started)
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8"); print(json.dumps(manifest, indent=2))

if __name__ == "__main__": main()
