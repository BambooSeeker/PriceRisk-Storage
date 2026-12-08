"""Run locked DEC-02 joint-residual risk-neutral Stochastic-MILP."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "dec_01"))
from run_dec01 import (  # noqa: E402
    Battery,
    constraint_residual,
    optimize_dispatch,
    settlement,
)


HOURS = 24
MODEL_NAME = "JointResidualScenario365 -> risk-neutral Stochastic-MILP"
BASELINE_NAME = "Lago-style WeeklyNaive_D-7 hourly price -> Point-MILP"
ORACLE_NAME = "Perfect-Foresight Oracle -> identical Point-MILP"
PANEL_SHA256 = "6294e479fce8d7100392032517e65f3e8fe6eb89651ec9a8c0f0929a3a90ce22"
SEED = 20260907
BOOTSTRAP_RESAMPLES = 2000
BLOCK_DAYS = 7
MAX_SCENARIOS = 365
MIN_SCENARIOS = 300
TOL = 1e-7


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def complete_price_days(panel_path: Path, market: str) -> dict[pd.Timestamp, np.ndarray]:
    price_col = f"price_da_{market}"
    panel = pd.read_parquet(panel_path, columns=["timestamp_utc", price_col])
    panel["timestamp_utc"] = pd.to_datetime(panel["timestamp_utc"], utc=True)
    panel = panel.set_index("timestamp_utc").sort_index()
    days: dict[pd.Timestamp, np.ndarray] = {}
    for day, frame in panel.groupby(panel.index.floor("D")):
        values = frame[price_col].to_numpy(dtype=float)
        if len(values) == HOURS and np.isfinite(values).all():
            days[day] = values
    return days


def residual_history(days: dict[pd.Timestamp, np.ndarray]) -> list[tuple[pd.Timestamp, np.ndarray]]:
    residuals = []
    for day in sorted(days):
        lag_day = day - pd.Timedelta(days=7)
        if lag_day in days:
            residuals.append((day, days[day] - days[lag_day]))
    return residuals


def historical_scenarios(
    target_day: pd.Timestamp,
    forecast: np.ndarray,
    residuals: list[tuple[pd.Timestamp, np.ndarray]],
) -> tuple[np.ndarray, list[pd.Timestamp]]:
    eligible = [(day, residual) for day, residual in residuals if day < target_day]
    selected = eligible[-MAX_SCENARIOS:]
    if len(selected) < MIN_SCENARIOS:
        raise ValueError(f"Only {len(selected)} historical scenarios for {target_day.date()}")
    dates = [item[0] for item in selected]
    scenarios = forecast[None, :] + np.stack([item[1] for item in selected])
    return scenarios, dates


def expected_profit(
    schedule: dict[str, np.ndarray | float | str], scenarios: np.ndarray, battery: Battery
) -> float:
    return float(np.mean([settlement(schedule, scenario, battery)[0] for scenario in scenarios]))


def circular_block_bootstrap(
    differences: np.ndarray,
    rng: np.random.Generator,
    resamples: int = BOOTSTRAP_RESAMPLES,
    block_days: int = BLOCK_DAYS,
) -> dict[str, float | int]:
    values = np.asarray(differences, dtype=float)
    n = len(values)
    if n == 0:
        raise ValueError("Bootstrap requires at least one paired difference")
    n_blocks = int(np.ceil(n / block_days))
    estimates = np.empty(resamples)
    offsets = np.arange(block_days)
    for draw in range(resamples):
        starts = rng.integers(0, n, size=n_blocks)
        indices = ((starts[:, None] + offsets[None, :]) % n).ravel()[:n]
        estimates[draw] = values[indices].mean()
    lower, upper = np.quantile(estimates, [0.025, 0.975])
    return {
        "paired_days": n,
        "mean_difference_eur": float(values.mean()),
        "ci95_lower_eur": float(lower),
        "ci95_upper_eur": float(upper),
        "resamples": resamples,
        "block_days": block_days,
        "seed": SEED,
    }


def plot_results(
    hourly: pd.DataFrame,
    daily: pd.DataFrame,
    market: str,
    selected_cases: dict[str, str | None],
    figure_dir: Path,
) -> list[str]:
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.18, "legend.frameon": False,
        "savefig.dpi": 300, "savefig.bbox": "tight",
    })
    outputs: list[str] = []
    for rule, day_text in selected_cases.items():
        if day_text is None:
            continue
        day = pd.Timestamp(day_text, tz="UTC")
        frame = hourly.loc[hourly["date"] == day]
        if frame.empty:
            continue
        fig, ax = plt.subplots(figsize=(6.75, 2.9))
        ax.fill_between(frame["hour"], frame["scenario_q10_eur_mwh"], frame["scenario_q90_eur_mwh"], color="#56B4E9", alpha=0.22, label="Joint-scenario q10-q90")
        ax.plot(frame["hour"], frame["actual_price_eur_mwh"], color="#0072B2", marker="o", ms=3, label="Actual day-ahead price")
        ax.plot(frame["hour"], frame["d7_forecast_eur_mwh"], color="#8C8C8C", ls=":", label="WeeklyNaive D-7")
        ax.plot(frame["hour"], frame["scenario_mean_eur_mwh"], color="#D55E00", marker="s", ms=2.5, ls="--", label="Scenario mean")
        ax.axhline(0, color="#555555", lw=0.7)
        ax.set(xlabel="Delivery hour (UTC)", ylabel="Price (EUR/MWh)", title=f"{market} | {MODEL_NAME} | {day.date()} | {rule}")
        ax.set_xticks(np.arange(0, 24, 3))
        ax.legend(ncol=2)
        stem = figure_dir / f"{market}_{rule}_actual_forecast_scenarios"
        fig.savefig(stem.with_suffix(".png"), dpi=300)
        fig.savefig(stem.with_suffix(".pdf"))
        plt.close(fig)
        outputs.extend([str(stem.with_suffix(".png")), str(stem.with_suffix(".pdf"))])

    worst_day = daily["stochastic_regret_eur"].idxmax()
    frame = hourly.loc[hourly["date"] == worst_day]
    fig, axes = plt.subplots(2, 1, figsize=(6.75, 4.6), sharex=True, gridspec_kw={"height_ratios": [1.2, 1]})
    axes[0].fill_between(frame["hour"], frame["scenario_q10_eur_mwh"], frame["scenario_q90_eur_mwh"], color="#56B4E9", alpha=0.22, label="q10-q90")
    axes[0].plot(frame["hour"], frame["actual_price_eur_mwh"], color="#0072B2", label="Actual")
    axes[0].plot(frame["hour"], frame["scenario_mean_eur_mwh"], color="#D55E00", ls="--", label="Scenario mean")
    axes[0].set_ylabel("EUR/MWh")
    axes[0].legend(ncol=3)
    axes[1].step(frame["hour"], frame["stochastic_charge_mw"], where="mid", color="#009E73", label="Charge")
    axes[1].step(frame["hour"], -frame["stochastic_discharge_mw"], where="mid", color="#D55E00", label="Discharge (-)")
    axes[1].plot(frame["hour"], frame["stochastic_soc_mwh"], color="#CC79A7", label="SOC")
    axes[1].set(xlabel="Delivery hour (UTC)", ylabel="MW / MWh")
    axes[1].legend(ncol=3)
    fig.suptitle(f"{market} | Stochastic-MILP highest-regret dispatch | {worst_day.date()}")
    stem = figure_dir / f"{market}_highest_regret_dispatch"
    fig.savefig(stem.with_suffix(".png"), dpi=300)
    fig.savefig(stem.with_suffix(".pdf"))
    plt.close(fig)
    outputs.extend([str(stem.with_suffix(".png")), str(stem.with_suffix(".pdf"))])

    fig, ax = plt.subplots(figsize=(6.75, 2.9))
    ax.plot(daily.index, daily["point_profit_eur"].cumsum(), color="#8C8C8C", ls=":", label="Point-MILP")
    ax.plot(daily.index, daily["stochastic_profit_eur"].cumsum(), color="#D55E00", label="Stochastic-MILP")
    ax.plot(daily.index, daily["oracle_profit_eur"].cumsum(), color="#0072B2", label="Oracle")
    ax.axhline(0, color="#555555", lw=0.7)
    ax.set(xlabel="Delivery date", ylabel="Cumulative profit (EUR)", title=f"{market} | DEC-02 cumulative realized profit")
    ax.legend(ncol=3)
    stem = figure_dir / f"{market}_cumulative_profit"
    fig.savefig(stem.with_suffix(".png"), dpi=300)
    fig.savefig(stem.with_suffix(".pdf"))
    plt.close(fig)
    outputs.extend([str(stem.with_suffix(".png")), str(stem.with_suffix(".pdf"))])
    return outputs


def run_market(
    panel_path: Path,
    market: str,
    battery: Battery,
    output_dir: Path,
    rng: np.random.Generator,
) -> tuple[dict, dict, list[str]]:
    dec01_hourly = pd.read_csv(output_dir.parents[1] / "DEC-01-point-milp-oracle" / "results" / f"DEC-01_{market}_hourly_actual_forecast_dispatch.csv", parse_dates=["timestamp_utc", "date"])
    dec01_daily = pd.read_csv(output_dir.parents[1] / "DEC-01-point-milp-oracle" / "results" / f"DEC-01_{market}_daily_metrics.csv", parse_dates=["date"]).set_index("date")
    dec01_metrics = json.loads((output_dir.parents[1] / "DEC-01-point-milp-oracle" / "results" / "DEC-01_metrics.json").read_text(encoding="utf-8"))["markets"][market]
    days = complete_price_days(panel_path, market)
    residuals = residual_history(days)
    hourly_rows, daily_rows, audit_rows = [], [], []
    max_equivalence_error = 0.0

    for day, point_frame in dec01_hourly.groupby("date", sort=True):
        day = pd.Timestamp(day)
        actual = point_frame["actual_price_eur_mwh"].to_numpy(dtype=float)
        forecast = point_frame["forecast_price_eur_mwh"].to_numpy(dtype=float)
        scenarios, scenario_dates = historical_scenarios(day, forecast, residuals)
        scenario_mean = scenarios.mean(axis=0)
        q10, q90 = np.quantile(scenarios, [0.1, 0.9], axis=0)
        stochastic = optimize_dispatch(scenario_mean, battery)
        duplicate_mean_dispatch = optimize_dispatch(scenarios.mean(axis=0), battery)
        schedule_error = max(
            float(np.max(np.abs(np.asarray(stochastic[key]) - np.asarray(duplicate_mean_dispatch[key]))))
            for key in ("charge_mw", "discharge_mw", "soc_mwh")
        )
        direct_expected = expected_profit(stochastic, scenarios, battery)
        mean_expected = settlement(stochastic, scenario_mean, battery)[0]
        equivalence_error = max(schedule_error, abs(direct_expected - mean_expected))
        max_equivalence_error = max(max_equivalence_error, equivalence_error)
        if equivalence_error > TOL:
            raise AssertionError(f"Risk-neutral equivalence failed for {market} {day.date()}: {equivalence_error}")
        stochastic_profit, stochastic_gross, stochastic_degradation = settlement(stochastic, actual, battery)
        oracle = optimize_dispatch(actual, battery)
        oracle_profit, _, _ = settlement(oracle, actual, battery)
        point_schedule = {
            "charge_mw": point_frame["point_charge_mw"].to_numpy(dtype=float),
            "discharge_mw": point_frame["point_discharge_mw"].to_numpy(dtype=float),
            "soc_mwh": point_frame["point_soc_mwh"].to_numpy(dtype=float),
        }
        point_profit, _, _ = settlement(point_schedule, actual, battery)
        residual = constraint_residual(stochastic, battery)
        if residual > TOL or oracle_profit + TOL < stochastic_profit:
            raise AssertionError(f"DEC-02 invariant failed for {market} {day.date()}")
        for hour, timestamp in enumerate(pd.to_datetime(point_frame["timestamp_utc"], utc=True)):
            hourly_rows.append({
                "market": market, "model": MODEL_NAME, "timestamp_utc": timestamp, "date": day,
                "hour": hour, "actual_price_eur_mwh": actual[hour], "d7_forecast_eur_mwh": forecast[hour],
                "scenario_mean_eur_mwh": scenario_mean[hour], "scenario_q10_eur_mwh": q10[hour],
                "scenario_q90_eur_mwh": q90[hour], "scenario_count": len(scenario_dates),
                "stochastic_charge_mw": stochastic["charge_mw"][hour],
                "stochastic_discharge_mw": stochastic["discharge_mw"][hour],
                "stochastic_soc_mwh": stochastic["soc_mwh"][hour],
            })
        daily_rows.append({
            "market": market, "model": MODEL_NAME, "date": day,
            "scenario_count": len(scenario_dates), "scenario_mean_mae": float(np.mean(np.abs(actual - scenario_mean))),
            "scenario_mean_rmse": float(np.sqrt(np.mean((actual - scenario_mean) ** 2))),
            "point_profit_eur": point_profit, "stochastic_profit_eur": stochastic_profit,
            "stochastic_gross_revenue_eur": stochastic_gross, "stochastic_degradation_eur": stochastic_degradation,
            "oracle_profit_eur": oracle_profit, "stochastic_regret_eur": oracle_profit - stochastic_profit,
            "point_regret_eur": oracle_profit - point_profit,
            "profit_difference_vs_point_eur": stochastic_profit - point_profit,
            "regret_reduction_vs_point_eur": (oracle_profit - point_profit) - (oracle_profit - stochastic_profit),
            "stochastic_throughput_mwh": float(np.sum(stochastic["charge_mw"] + stochastic["discharge_mw"])),
            "max_constraint_residual": residual, "risk_neutral_equivalence_error": equivalence_error,
        })
        audit_rows.append({
            "market": market, "target_date": day, "scenario_count": len(scenario_dates),
            "oldest_residual_date": scenario_dates[0], "newest_residual_date": scenario_dates[-1],
            "strictly_historical": scenario_dates[-1] < day,
        })

    hourly = pd.DataFrame(hourly_rows)
    daily = pd.DataFrame(daily_rows).set_index("date").sort_index()
    audit = pd.DataFrame(audit_rows)
    if hourly.empty or not np.isfinite(hourly[["actual_price_eur_mwh", "d7_forecast_eur_mwh", "scenario_mean_eur_mwh", "scenario_q10_eur_mwh", "scenario_q90_eur_mwh"]]).all().all():
        raise AssertionError(f"Missing or non-finite price output for {market}")
    if np.allclose(hourly["scenario_mean_eur_mwh"], 0) or not audit["strictly_historical"].all() or int(audit["scenario_count"].min()) < MIN_SCENARIOS:
        raise AssertionError(f"Scenario gate failed for {market}")

    hourly.to_csv(output_dir / f"DEC-02_{market}_hourly_actual_forecast_scenarios_dispatch.csv", index=False)
    daily.to_csv(output_dir / f"DEC-02_{market}_daily_metrics.csv")
    audit.to_csv(output_dir / f"DEC-02_{market}_scenario_pool_audit.csv", index=False)
    profit_bootstrap = circular_block_bootstrap(daily["profit_difference_vs_point_eur"].to_numpy(), rng)
    regret_bootstrap = circular_block_bootstrap(daily["regret_reduction_vs_point_eur"].to_numpy(), rng)
    bootstrap = {"profit_difference_stochastic_minus_point": profit_bootstrap, "regret_reduction_point_minus_stochastic": regret_bootstrap}
    (output_dir / f"DEC-02_{market}_bootstrap.json").write_text(json.dumps(bootstrap, indent=2), encoding="utf-8")

    stochastic_total = float(daily["stochastic_profit_eur"].sum())
    oracle_total = float(daily["oracle_profit_eur"].sum())
    point_total = float(daily["point_profit_eur"].sum())
    metrics = {
        "market": market, "model": MODEL_NAME, "baseline": BASELINE_NAME, "oracle_model": ORACLE_NAME,
        "days": int(len(daily)), "hours": int(len(hourly)), "scenario_count_min": int(daily["scenario_count"].min()),
        "scenario_count_max": int(daily["scenario_count"].max()),
        "scenario_mean_mae_eur_mwh": float(np.mean(np.abs(hourly["actual_price_eur_mwh"] - hourly["scenario_mean_eur_mwh"]))),
        "scenario_mean_rmse_eur_mwh": float(np.sqrt(np.mean((hourly["actual_price_eur_mwh"] - hourly["scenario_mean_eur_mwh"]) ** 2))),
        "scenario_mean_wmape": float(np.sum(np.abs(hourly["actual_price_eur_mwh"] - hourly["scenario_mean_eur_mwh"])) / np.sum(np.abs(hourly["actual_price_eur_mwh"]))),
        "point_total_realized_profit_eur": point_total, "stochastic_total_realized_profit_eur": stochastic_total,
        "oracle_total_profit_eur": oracle_total, "stochastic_total_regret_eur": oracle_total - stochastic_total,
        "stochastic_mean_daily_regret_eur": float(daily["stochastic_regret_eur"].mean()),
        "stochastic_oracle_revenue_gap_fraction": float((oracle_total - stochastic_total) / oracle_total),
        "stochastic_mean_daily_profit_eur": float(daily["stochastic_profit_eur"].mean()),
        "stochastic_5pct_daily_profit_eur": float(daily["stochastic_profit_eur"].quantile(0.05)),
        "stochastic_negative_profit_days": int((daily["stochastic_profit_eur"] < 0).sum()),
        "profit_difference_vs_point_total_eur": stochastic_total - point_total,
        "max_constraint_residual": float(daily["max_constraint_residual"].max()),
        "max_risk_neutral_equivalence_error": max_equivalence_error,
        "strictly_historical_all_days": bool(audit["strictly_historical"].all()),
        "selected_cases": dec01_metrics["selected_cases"], "bootstrap": bootstrap,
    }
    figures = plot_results(hourly, daily, market, dec01_metrics["selected_cases"], output_dir / "figures")
    return metrics, bootstrap, figures


def main() -> None:
    panel_path = ROOT / "data" / "processed" / "rep_04" / "core_forecast_decision_panel.parquet"
    output_dir = ROOT / "experiments" / "DEC-02-stochastic-milp" / "results"
    (output_dir / "figures").mkdir(parents=True, exist_ok=True)
    actual_hash = sha256(panel_path)
    if actual_hash != PANEL_SHA256:
        raise RuntimeError(f"Panel hash mismatch: {actual_hash}")
    battery = Battery()
    rng = np.random.default_rng(SEED)
    all_metrics, all_bootstrap, figures = {}, {}, []
    for market in ("FR", "ES"):
        metrics, bootstrap, market_figures = run_market(panel_path, market, battery, output_dir, rng)
        all_metrics[market] = metrics
        all_bootstrap[market] = bootstrap
        figures.extend([str(Path(path).relative_to(output_dir)) for path in market_figures])
    metrics_path = output_dir / "DEC-02_metrics.json"
    metrics_path.write_text(json.dumps({"experiment": "DEC-02", "markets": all_metrics}, indent=2), encoding="utf-8")
    try:
        git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except (OSError, subprocess.SubprocessError):
        git_commit = None
    numeric_results = ["DEC-02_metrics.json"]
    for market in ("FR", "ES"):
        numeric_results.extend([
            f"DEC-02_{market}_hourly_actual_forecast_scenarios_dispatch.csv",
            f"DEC-02_{market}_daily_metrics.csv", f"DEC-02_{market}_scenario_pool_audit.csv",
            f"DEC-02_{market}_bootstrap.json",
        ])
    manifest = {
        "experiment": "DEC-02", "status_at_run": "running", "model_name": MODEL_NAME,
        "baseline_name": BASELINE_NAME, "oracle_name": ORACLE_NAME,
        "reproduction_status": "own-panel risk-neutral decision baseline",
        "numeric_results": numeric_results, "figures": figures,
        "input_panel": str(panel_path.relative_to(ROOT)), "panel_sha256": actual_hash,
        "battery": asdict(battery), "test_window": ["2023-01-01T00:00:00Z", "2023-12-31T23:00:00Z"],
        "scenario_rule": "most recent 365 complete strictly historical D-7 residual-day vectors",
        "bootstrap": {"seed": SEED, "resamples": BOOTSTRAP_RESAMPLES, "block_days": BLOCK_DAYS},
        "code_sha256": sha256(Path(__file__)), "git_commit": git_commit,
        "environment": {"python": sys.version, "platform": platform.platform(), "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__, "matplotlib": plt.matplotlib.__version__},
        "units": {"price": "EUR/MWh", "power": "MW", "energy": "MWh", "profit": "EUR"},
        "inverse_scaling": "none; prices remain in source EUR/MWh",
    }
    (output_dir / "DEC-02_result_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"experiment": "DEC-02", "metrics": all_metrics}, indent=2))


if __name__ == "__main__":
    main()
