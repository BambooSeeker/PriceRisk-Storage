"""Run the locked MODEL-01 common probability-to-decision evaluation."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "dec_01"))
sys.path.insert(0, str(ROOT / "code" / "dec_02"))
sys.path.insert(0, str(ROOT / "code" / "dec_03"))
from run_dec01 import Battery, constraint_residual, optimize_dispatch, settlement
from run_dec03 import optimize_cvar

DELIVERY_HORIZONS = (23, 24, 25)
SCENARIOS = 365
SEED = 20260909
BOOTSTRAP_SEED = 20260907
BOOTSTRAP_RESAMPLES = 2000
BLOCK_DAYS = 7
ALPHA = 0.95
LAMBDAS = (0.0, 0.25, 0.50, 1.0)
PANEL_SHA256 = "6294e479fce8d7100392032517e65f3e8fe6eb89651ec9a8c0f0929a3a90ce22"
MODELS = {
    "TFT-quantile": ROOT / "experiments/MODEL-01-deep-probabilistic-baseline/results/modern_probability/calibrated_correction_20260918/tft_quantile_rolling_2023",
    "PatchTST-quantile": ROOT / "experiments/MODEL-01-deep-probabilistic-baseline/results/modern_probability/calibrated_correction_20260918/patchtst_quantile_rolling_2023",
    "iTransformer-quantile": ROOT / "experiments/MODEL-01-deep-probabilistic-baseline/results/modern_probability/calibrated_correction_20260918/itransformer_quantile_rolling_2023",
    "Chronos-2-probabilistic-LoRA": ROOT / "experiments/MODEL-01-deep-probabilistic-baseline/results/modern_probability/calibrated_correction_20260918/chronos2_lora_rolling_2023",
}
OUT = ROOT / "experiments/MODEL-01-deep-probabilistic-baseline/results/common_probability_decision_correction_20260918"
DEC01 = ROOT / "experiments/DEC-01-point-milp-oracle/results"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git_revision() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None


def load_predictions(model: str, market: str) -> pd.DataFrame:
    path = MODELS[model]
    candidates = [path / f"{market}_predictions_calibrated.csv"]
    source = next((item for item in candidates if item.exists()), None)
    if source is None:
        raise FileNotFoundError(
            f"{model}: missing validation-calibrated {market} predictions; "
            "mixed raw/calibrated decision comparison is forbidden"
        )
    frame = pd.read_csv(source)
    frame = frame.rename(columns={"q10_raw": "q10_raw", "q90_raw": "q90_raw"})
    needed = {"date", "hour", "actual", "q10", "q50", "q90"}
    if not needed.issubset(frame.columns):
        raise ValueError(f"{model} {market}: missing {sorted(needed - set(frame.columns))}")
    frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
    frame["hour"] = frame["hour"].astype(int)
    frame["model"] = model
    frame["market"] = market
    return frame.sort_values(["date", "hour"]).reset_index(drop=True)


def complete_history_correlation(panel_path: Path, market: str, horizon: int = 24) -> np.ndarray:
    column = f"price_da_{market}"
    panel = pd.read_parquet(panel_path, columns=["timestamp_utc", column])
    panel["timestamp_utc"] = pd.to_datetime(panel["timestamp_utc"], utc=True)
    panel = panel.set_index("timestamp_utc").sort_index()
    history = panel.loc["2018-01-01":"2022-12-31 23:00:00", column]
    values = history.dropna().to_numpy(dtype=float)
    if len(values) < 24 * 365:
        raise ValueError(f"{market}: too few historical hours for correlation")
    centered = values - values.mean()
    variance = float(np.dot(centered, centered))
    autocorrelation = np.ones(horizon)
    for lag in range(1, horizon):
        autocorrelation[lag] = float(np.dot(centered[:-lag], centered[lag:]) / variance)
    corr = scipy.linalg.toeplitz(autocorrelation)
    corr = 0.85 * corr + 0.15 * np.eye(horizon)
    eigenvalues, eigenvectors = np.linalg.eigh(corr)
    eigenvalues = np.maximum(eigenvalues, 1e-6)
    corr = eigenvectors @ np.diag(eigenvalues) @ eigenvectors.T
    scale = np.sqrt(np.diag(corr))
    return corr / np.outer(scale, scale)


def inverse_piecewise(u: np.ndarray, q10: np.ndarray, q50: np.ndarray, q90: np.ndarray) -> np.ndarray:
    z10, z50, z90 = -1.2815515655446004, 0.0, 1.2815515655446004
    lower_slope = np.maximum((q50 - q10) / (z50 - z10), 1e-6)
    upper_slope = np.maximum((q90 - q50) / (z90 - z50), 1e-6)
    z = scipy.stats.norm.ppf(np.clip(u, 1e-6, 1 - 1e-6))
    result = np.where(
        z <= z10,
        q10[None, :] + lower_slope[None, :] * (z - z10),
        np.where(
            z <= z50,
            q10[None, :] + (q50 - q10)[None, :] * (z - z10) / (z50 - z10),
            np.where(
                z <= z90,
                q50[None, :] + (q90 - q50)[None, :] * (z - z50) / (z90 - z50),
                q90[None, :] + upper_slope[None, :] * (z - z90),
            ),
        ),
    )
    return result


def make_scenarios(
    q10: np.ndarray,
    q50: np.ndarray,
    q90: np.ndarray,
    corr: np.ndarray,
    base_normals: np.ndarray,
) -> np.ndarray:
    chol = np.linalg.cholesky(corr)
    base_normals = np.asarray(base_normals, dtype=float)
    if base_normals.ndim != 2 or base_normals.shape[1] != len(q10):
        raise ValueError(f"invalid copula draw shape: {base_normals.shape}")
    normals = base_normals @ chol.T
    uniforms = scipy.stats.norm.cdf(normals)
    scenarios = inverse_piecewise(uniforms, q10, q50, q90)
    if not np.isfinite(scenarios).all() or scenarios.shape != base_normals.shape:
        raise AssertionError("invalid scenario output")
    return scenarios


def bootstrap(values: np.ndarray, seed: int = BOOTSTRAP_SEED) -> dict:
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(values)
    block_count = int(np.ceil(n / BLOCK_DAYS))
    draws = np.empty(BOOTSTRAP_RESAMPLES)
    offsets = np.arange(BLOCK_DAYS)
    for i in range(BOOTSTRAP_RESAMPLES):
        starts = rng.integers(0, n, size=block_count)
        indices = ((starts[:, None] + offsets[None, :]) % n).ravel()[:n]
        draws[i] = values[indices].mean()
    low, high = np.quantile(draws, [0.025, 0.975])
    return {"n_days": n, "mean": float(values.mean()), "ci95_low": float(low), "ci95_high": float(high), "resamples": BOOTSTRAP_RESAMPLES, "block_days": BLOCK_DAYS, "seed": seed}


def run_market(
    market: str,
    frames: dict[str, pd.DataFrame],
    correlations: dict[int, np.ndarray] | np.ndarray,
    battery: Battery,
) -> dict:
    common_days = sorted(set.intersection(*(set(frame.date.unique()) for frame in frames.values())))
    if not common_days:
        raise ValueError(f"{market}: no common days")
    daily_rows = []
    hourly_rows = []
    scenario_audit = []
    rng = np.random.default_rng(SEED + (0 if market == "FR" else 1))
    for date in common_days:
        actual = frames[next(iter(frames))].loc[frames[next(iter(frames))].date == date].sort_values("hour").actual.to_numpy(float)
        horizon = len(actual)
        if horizon not in DELIVERY_HORIZONS:
            continue
        corr = correlations[horizon] if isinstance(correlations, dict) else correlations
        if corr.shape != (horizon, horizon):
            raise ValueError(f"{market} {date}: correlation shape {corr.shape} for {horizon} periods")
        oracle = optimize_dispatch(actual, battery)
        oracle_profit = settlement(oracle, actual, battery)[0]
        # One fixed latent draw matrix is shared by every model on this target day.
        # This isolates differences in decision quality from Monte Carlo noise.
        base_normals = rng.standard_normal((SCENARIOS, horizon))
        copula_draw_hash = hashlib.sha256(base_normals.tobytes()).hexdigest()
        model_schedules = {}
        model_scenarios = {}
        for model, frame in frames.items():
            row = frame.loc[frame.date == date].sort_values("hour")
            q10, q50, q90 = (row[name].to_numpy(float) for name in ("q10", "q50", "q90"))
            if not ((q10 <= q50) & (q50 <= q90)).all():
                raise AssertionError(f"{model} {market} {date}: quantile crossing")
            model_scenarios[model] = make_scenarios(q10, q50, q90, corr, base_normals)
            model_schedules[model] = {}
        for model, scenarios in model_scenarios.items():
            expected = scenarios.mean(axis=0)
            for lam in LAMBDAS:
                schedule = optimize_cvar(scenarios, lam, battery, alpha=ALPHA)
                if lam == 0.0:
                    mean_schedule = optimize_dispatch(expected, battery)
                    for field in ("charge_mw", "discharge_mw", "soc_mwh"):
                        if not np.allclose(schedule[field], mean_schedule[field], atol=1e-7, rtol=0.0):
                            raise AssertionError(
                                f"{model} {market} {date}: lambda=0 does not match mean-price dispatch"
                            )
                realized_profit = settlement(schedule, actual, battery)[0]
                # The CVaR solver minimizes loss = negative scenario profit.
                scenario_losses = -np.asarray(
                    [settlement(schedule, scenario, battery)[0] for scenario in scenarios]
                )
                key = f"{model}|lambda={lam:g}"
                model_schedules[model][lam] = (schedule, realized_profit, scenario_losses)
                cvar_cutoff = np.quantile(scenario_losses, ALPHA, method="higher")
                daily_rows.append({
                    "market": market, "model": model, "date": date, "risk_weight": lam,
                    "actual_price_mean": float(actual.mean()), "forecast_q50_mae": float(np.abs(actual - frames[model].loc[frames[model].date == date].sort_values("hour").q50.to_numpy(float)).mean()),
                    "scenario_expected_profit_eur": float(-scenario_losses.mean()),
                    "scenario_cvar_loss_eur": float(np.mean(scenario_losses[scenario_losses >= cvar_cutoff])),
                    "realized_profit_eur": float(realized_profit), "oracle_profit_eur": float(oracle_profit),
                    "regret_eur": float(oracle_profit - realized_profit),
                    "realized_throughput_mwh": float(schedule["throughput_mwh"]),
                    "realized_constraint_residual": float(constraint_residual(schedule, battery)),
                    "scenario_count": SCENARIOS,
                })
            q10s, q90s = np.quantile(scenarios, [0.1, 0.9], axis=0)
            q50s = scenarios.mean(axis=0)
            schedule = model_schedules[model][0.0][0]
            for hour in range(horizon):
                hourly_rows.append({
                    "market": market, "model": model, "date": date, "hour": hour,
                    "actual_price_eur_mwh": actual[hour],
                    "scenario_mean_eur_mwh": q50s[hour], "scenario_q10_eur_mwh": q10s[hour], "scenario_q90_eur_mwh": q90s[hour],
                    "stochastic_charge_mw": schedule["charge_mw"][hour], "stochastic_discharge_mw": schedule["discharge_mw"][hour],
                    "stochastic_soc_mwh": schedule["soc_mwh"][hour], "scenario_count": SCENARIOS,
                })
            scenario_audit.append({
                "market": market,
                "model": model,
                "target_date": date,
                "scenario_count": SCENARIOS,
                "copula_source_end": "2022-12-31",
                "weekly_naive_residuals_used": False,
                "shared_copula_draw_sha256": copula_draw_hash,
            })
    daily = pd.DataFrame(daily_rows)
    hourly = pd.DataFrame(hourly_rows)
    audit = pd.DataFrame(scenario_audit)
    metrics = {}
    bootstraps = {}
    for model in frames:
        subset = daily[daily.model == model]
        metrics[model] = {"days": int(subset.date.nunique()), "rows": int(len(subset)), "forecast_q50_mae": float(subset[subset.risk_weight == 0].forecast_q50_mae.mean()), "policies": {}}
        for lam in LAMBDAS:
            p = subset[subset.risk_weight == lam]
            metrics[model]["policies"][f"lambda={lam:g}"] = {
                "total_realized_profit_eur": float(p.realized_profit_eur.sum()),
                "mean_daily_profit_eur": float(p.realized_profit_eur.mean()),
                "realized_5pct_daily_profit_eur": float(p.realized_profit_eur.quantile(0.05)),
                "negative_profit_days": int((p.realized_profit_eur < 0).sum()),
                "mean_daily_regret_eur": float(p.regret_eur.mean()),
                "total_regret_eur": float(p.regret_eur.sum()),
                "mean_scenario_expected_profit_eur": float(p.scenario_expected_profit_eur.mean()),
                "mean_scenario_cvar_loss_eur": float(p.scenario_cvar_loss_eur.mean()),
                "mean_throughput_mwh": float(p.realized_throughput_mwh.mean()),
                "max_constraint_residual": float(p.realized_constraint_residual.max()),
            }
        base = subset[subset.risk_weight == 0].set_index("date")
        for lam in LAMBDAS[1:]:
            other = subset[subset.risk_weight == lam].set_index("date")
            bootstraps[f"{model}|lambda={lam:g}|profit_vs_lambda0"] = bootstrap((other.realized_profit_eur - base.realized_profit_eur).to_numpy())
            bootstraps[f"{model}|lambda={lam:g}|regret_reduction_vs_lambda0"] = bootstrap((base.regret_eur - other.regret_eur).to_numpy())
    daily.to_csv(OUT / f"{market}_daily_metrics.csv", index=False)
    hourly.to_csv(OUT / f"{market}_hourly_scenario_dispatch.csv", index=False)
    audit.to_csv(OUT / f"{market}_scenario_audit.csv", index=False)
    (OUT / f"{market}_bootstrap.json").write_text(json.dumps({k: v for k, v in bootstraps.items() if k.startswith(tuple(frames))}, indent=2), encoding="utf-8")
    return {"market": market, "common_days": [str(day.date()) for day in common_days], "days": len(common_days), "models": metrics, "bootstraps": bootstraps}


def plot_results(summary: dict) -> list[str]:
    outputs = []
    for market in summary:
        daily = pd.read_csv(OUT / f"{market}_daily_metrics.csv", parse_dates=["date"])
        fig, ax = plt.subplots(figsize=(8, 4))
        for model in MODELS:
            x = daily[(daily.model == model) & (daily.risk_weight == 0)].sort_values("date")
            if len(x):
                ax.plot(x.date, x.realized_profit_eur.cumsum(), label=model)
        ax.set(title=f"{market} | MODEL-01 probability-to-decision | risk-neutral cumulative profit", xlabel="Delivery date", ylabel="Cumulative profit (EUR)")
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        stem = OUT / "figures" / f"{market}_model01_risk_neutral_cumulative_profit"
        fig.savefig(stem.with_suffix(".png"), dpi=300)
        fig.savefig(stem.with_suffix(".pdf"))
        plt.close(fig)
        outputs.extend([str(stem.with_suffix(".png").relative_to(OUT)), str(stem.with_suffix(".pdf").relative_to(OUT))])
    return outputs


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    panel = ROOT / "data/processed/rep_04/core_forecast_decision_panel.parquet"
    if sha256(panel) != PANEL_SHA256:
        raise RuntimeError("panel hash mismatch")
    battery = Battery()
    correlations = {
        market: {
            horizon: complete_history_correlation(panel, market, horizon)
            for horizon in DELIVERY_HORIZONS
        }
        for market in ("FR", "ES")
    }
    summaries = {}
    for market in ("FR", "ES"):
        frames = {model: load_predictions(model, market) for model in MODELS}
        summaries[market] = run_market(market, frames, correlations[market], battery)
    figures = plot_results(summaries)
    manifest = {
        "experiment": "MODEL-01-common-probability-decision",
        "status_at_run": "running",
        "models": list(MODELS),
        "markets": list(summaries),
        "scenario_rule": "365 Gaussian-copula joint scenarios mapped from model q10/q50/q90; correlation estimated from complete 2018-2022 actual price days",
        "weekly_naive_residuals_used": False,
        "seed": SEED,
        "scenario_count": SCENARIOS,
        "delivery_horizons": list(DELIVERY_HORIZONS),
        "dependence_estimator": "shrunk Toeplitz correlation from 2018-2022 hourly price autocorrelation",
        "alpha": ALPHA,
        "lambdas": list(LAMBDAS),
        "panel_sha256": PANEL_SHA256,
        "battery": asdict(battery),
        "figures": figures,
        "environment": {"python": sys.version, "platform": platform.platform(), "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__, "matplotlib": matplotlib.__version__},
        "code_sha256": sha256(Path(__file__)),
        "git_commit": git_revision(),
    }
    (OUT / "MODEL-01_common_decision_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (OUT / "MODEL-01_common_decision_summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    print(json.dumps({"experiment": manifest["experiment"], "markets": {m: {"days": x["days"], "models": list(x["models"])} for m, x in summaries.items()}}, indent=2))


if __name__ == "__main__":
    main()
