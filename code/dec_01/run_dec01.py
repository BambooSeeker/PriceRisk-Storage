"""Run locked DEC-01 Point-MILP and perfect-foresight oracle."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.optimize import Bounds, LinearConstraint, milp


HOURS = 24
MODEL_NAME = "Lago-style WeeklyNaive_D-7 hourly price -> Point-MILP"
ORACLE_NAME = "Perfect-Foresight Oracle -> identical Point-MILP"
PANEL_SHA256 = "6294e479fce8d7100392032517e65f3e8fe6eb89651ec9a8c0f0929a3a90ce22"
TOL = 1e-7


@dataclass(frozen=True)
class Battery:
    capacity_mwh: float = 1.0
    power_mw: float = 1.0
    charge_efficiency: float = 0.95
    discharge_efficiency: float = 0.95
    degradation_eur_per_mwh_throughput: float = 5.0
    initial_soc_mwh: float = 0.0
    terminal_soc_mwh: float = 0.0


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def optimize_dispatch(prices: np.ndarray, battery: Battery) -> dict[str, np.ndarray | float | str]:
    prices = np.asarray(prices, dtype=float).reshape(-1)
    hours = len(prices)
    if hours < 1 or not np.isfinite(prices).all():
        raise ValueError("Dispatch prices contain non-finite values")

    # Blocks: charge, discharge, end-of-hour SOC, charge-mode binary.
    n = hours * 4
    charge = slice(0, hours)
    discharge = slice(hours, 2 * hours)
    soc = slice(2 * hours, 3 * hours)
    mode = slice(3 * hours, 4 * hours)

    objective = np.zeros(n)
    objective[charge] = prices + battery.degradation_eur_per_mwh_throughput
    objective[discharge] = -prices + battery.degradation_eur_per_mwh_throughput
    lower = np.zeros(n)
    upper = np.r_[
        np.full(hours, battery.power_mw),
        np.full(hours, battery.power_mw),
        np.full(hours, battery.capacity_mwh),
        np.ones(hours),
    ]
    integrality = np.zeros(n)
    integrality[mode] = 1

    equalities, rhs = [], []
    for hour in range(hours):
        row = np.zeros(n)
        row[soc.start + hour] = 1.0
        if hour:
            row[soc.start + hour - 1] = -1.0
            initial = 0.0
        else:
            initial = battery.initial_soc_mwh
        row[charge.start + hour] = -battery.charge_efficiency
        row[discharge.start + hour] = 1.0 / battery.discharge_efficiency
        equalities.append(row)
        rhs.append(initial)
    terminal = np.zeros(n)
    terminal[soc.stop - 1] = 1.0
    equalities.append(terminal)
    rhs.append(battery.terminal_soc_mwh)

    inequalities, upper_ineq = [], []
    for hour in range(hours):
        row_charge = np.zeros(n)
        row_charge[charge.start + hour] = 1.0
        row_charge[mode.start + hour] = -battery.power_mw
        inequalities.append(row_charge)
        upper_ineq.append(0.0)
        row_discharge = np.zeros(n)
        row_discharge[discharge.start + hour] = 1.0
        row_discharge[mode.start + hour] = battery.power_mw
        inequalities.append(row_discharge)
        upper_ineq.append(battery.power_mw)

    result = milp(
        c=objective,
        integrality=integrality,
        bounds=Bounds(lower, upper),
        constraints=[
            LinearConstraint(np.asarray(equalities), rhs, rhs),
            LinearConstraint(np.asarray(inequalities), -np.inf, upper_ineq),
        ],
        options={"time_limit": 30.0},
    )
    if not result.success:
        raise RuntimeError(f"MILP failed: {result.message}")
    x = result.x
    return {
        "charge_mw": x[charge],
        "discharge_mw": x[discharge],
        "soc_mwh": x[soc],
        "mode_charge": np.rint(x[mode]),
        "solver_message": result.message,
    }


def settlement(schedule: dict[str, np.ndarray | float | str], actual: np.ndarray, battery: Battery) -> tuple[float, float, float]:
    charge = np.asarray(schedule["charge_mw"], dtype=float)
    discharge = np.asarray(schedule["discharge_mw"], dtype=float)
    gross = float(np.sum(np.asarray(actual) * (discharge - charge)))
    degradation = float(battery.degradation_eur_per_mwh_throughput * np.sum(charge + discharge))
    return gross - degradation, gross, degradation


def constraint_residual(schedule: dict[str, np.ndarray | float | str], battery: Battery) -> float:
    charge = np.asarray(schedule["charge_mw"], dtype=float)
    discharge = np.asarray(schedule["discharge_mw"], dtype=float)
    soc = np.asarray(schedule["soc_mwh"], dtype=float)
    previous = np.r_[battery.initial_soc_mwh, soc[:-1]]
    dynamics = soc - previous - battery.charge_efficiency * charge + discharge / battery.discharge_efficiency
    violations = [
        np.max(np.abs(dynamics)),
        abs(soc[-1] - battery.terminal_soc_mwh),
        max(0.0, -float(soc.min())),
        max(0.0, float(soc.max()) - battery.capacity_mwh),
        max(0.0, float(charge.max()) - battery.power_mw),
        max(0.0, float(discharge.max()) - battery.power_mw),
        float(np.max(charge * discharge)),
    ]
    return float(max(violations))


def load_days(panel_path: Path, market: str) -> list[tuple[pd.Timestamp, pd.DataFrame]]:
    panel = pd.read_parquet(panel_path, columns=["timestamp_utc", f"price_da_{market}", f"core_complete_{market}"])
    panel["timestamp_utc"] = pd.to_datetime(panel["timestamp_utc"], utc=True)
    panel = panel.set_index("timestamp_utc").sort_index()
    price_col, mask_col = f"price_da_{market}", f"core_complete_{market}"
    panel["forecast"] = panel[price_col].shift(freq="7D")
    test = panel.loc["2023-01-01":"2023-12-31 23:00:00"]
    days = []
    for day, frame in test.groupby(test.index.floor("D")):
        eligible = len(frame) == HOURS and frame[mask_col].fillna(False).all()
        eligible &= np.isfinite(frame[[price_col, "forecast"]].to_numpy(dtype=float)).all()
        if eligible:
            days.append((day, frame))
    return days


def select_cases(daily: pd.DataFrame) -> dict[str, pd.Timestamp | None]:
    ordinary_idx = (daily["forecast_mae"] - daily["forecast_mae"].median()).abs().idxmin()
    spike_idx = daily["actual_max"].idxmax()
    min_idx = daily["actual_min"].idxmin()
    negative_idx = min_idx if daily.loc[min_idx, "actual_min"] < 0 else None
    return {
        "ordinary_median_mae": ordinary_idx,
        "largest_realized_spike": spike_idx,
        "minimum_negative_price": negative_idx,
        "highest_regret": daily["regret_eur"].idxmax(),
    }


def plot_cases(hourly: pd.DataFrame, daily: pd.DataFrame, market: str, figure_dir: Path) -> list[str]:
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.18, "legend.frameon": False,
        "savefig.dpi": 300, "savefig.bbox": "tight",
    })
    outputs = []
    for rule, day in select_cases(daily).items():
        if day is None:
            continue
        frame = hourly.loc[hourly["date"] == day]
        fig, ax = plt.subplots(figsize=(6.75, 2.8))
        ax.plot(frame["hour"], frame["actual_price_eur_mwh"], color="#0072B2", marker="o", ms=3, label="Actual day-ahead price")
        ax.plot(frame["hour"], frame["forecast_price_eur_mwh"], color="#D55E00", marker="s", ms=2.8, ls="--", label="WeeklyNaive D-7")
        ax.axhline(0, color="#555555", lw=0.7)
        ax.set(xlabel="Delivery hour (UTC)", ylabel="Price (EUR/MWh)", title=f"{market} | {MODEL_NAME} | {day.date()} | {rule}")
        ax.set_xticks(np.arange(0, 24, 3))
        ax.legend(ncol=2)
        stem = figure_dir / f"{market}_{rule}_actual_vs_forecast"
        fig.savefig(stem.with_suffix(".png"), dpi=300)
        fig.savefig(stem.with_suffix(".pdf"))
        plt.close(fig)
        outputs.extend([str(stem.with_suffix(".png")), str(stem.with_suffix(".pdf"))])

    day = select_cases(daily)["highest_regret"]
    frame = hourly.loc[hourly["date"] == day]
    fig, axes = plt.subplots(2, 1, figsize=(6.75, 4.5), sharex=True, gridspec_kw={"height_ratios": [1.2, 1]})
    axes[0].plot(frame["hour"], frame["actual_price_eur_mwh"], color="#0072B2", label="Actual price")
    axes[0].plot(frame["hour"], frame["forecast_price_eur_mwh"], color="#D55E00", ls="--", label="D-7 forecast")
    axes[0].set_ylabel("EUR/MWh")
    axes[0].legend(ncol=2)
    axes[1].step(frame["hour"], frame["point_charge_mw"], where="mid", color="#009E73", label="Charge")
    axes[1].step(frame["hour"], -frame["point_discharge_mw"], where="mid", color="#D55E00", label="Discharge (-)")
    axes[1].plot(frame["hour"], frame["point_soc_mwh"], color="#CC79A7", label="SOC")
    axes[1].set(xlabel="Delivery hour (UTC)", ylabel="MW / MWh")
    axes[1].legend(ncol=3)
    fig.suptitle(f"{market} | Point-MILP highest-regret dispatch | {day.date()}")
    stem = figure_dir / f"{market}_highest_regret_dispatch"
    fig.savefig(stem.with_suffix(".png"), dpi=300)
    fig.savefig(stem.with_suffix(".pdf"))
    plt.close(fig)
    outputs.extend([str(stem.with_suffix(".png")), str(stem.with_suffix(".pdf"))])

    fig, ax = plt.subplots(figsize=(6.75, 2.8))
    ax.plot(daily.index, daily["point_profit_eur"].cumsum(), color="#D55E00", label="Point-MILP realized")
    ax.plot(daily.index, daily["oracle_profit_eur"].cumsum(), color="#0072B2", label="Perfect-foresight oracle")
    ax.axhline(0, color="#555555", lw=0.7)
    ax.set(xlabel="Delivery date", ylabel="Cumulative profit (EUR)", title=f"{market} | DEC-01 cumulative realized profit")
    ax.legend()
    stem = figure_dir / f"{market}_cumulative_profit"
    fig.savefig(stem.with_suffix(".png"), dpi=300)
    fig.savefig(stem.with_suffix(".pdf"))
    plt.close(fig)
    outputs.extend([str(stem.with_suffix(".png")), str(stem.with_suffix(".pdf"))])
    return outputs


def run_market(panel_path: Path, market: str, battery: Battery, output_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict, list[str]]:
    rows_hourly, rows_daily = [], []
    for day, frame in load_days(panel_path, market):
        actual = frame[f"price_da_{market}"].to_numpy(dtype=float)
        forecast = frame["forecast"].to_numpy(dtype=float)
        point = optimize_dispatch(forecast, battery)
        oracle = optimize_dispatch(actual, battery)
        point_profit, point_gross, point_degradation = settlement(point, actual, battery)
        oracle_profit, oracle_gross, oracle_degradation = settlement(oracle, actual, battery)
        point_residual = constraint_residual(point, battery)
        oracle_residual = constraint_residual(oracle, battery)
        if point_residual > TOL or oracle_residual > TOL or oracle_profit < -TOL or oracle_profit + TOL < point_profit:
            raise AssertionError(f"DEC-01 invariant failed for {market} {day.date()}")
        for hour, timestamp in enumerate(frame.index):
            rows_hourly.append({
                "market": market, "model": MODEL_NAME, "timestamp_utc": timestamp, "date": day, "hour": hour,
                "actual_price_eur_mwh": actual[hour], "forecast_price_eur_mwh": forecast[hour],
                "point_charge_mw": point["charge_mw"][hour], "point_discharge_mw": point["discharge_mw"][hour], "point_soc_mwh": point["soc_mwh"][hour],
                "oracle_charge_mw": oracle["charge_mw"][hour], "oracle_discharge_mw": oracle["discharge_mw"][hour], "oracle_soc_mwh": oracle["soc_mwh"][hour],
            })
        rows_daily.append({
            "market": market, "model": MODEL_NAME, "date": day,
            "forecast_mae": float(np.mean(np.abs(actual - forecast))),
            "forecast_rmse": float(np.sqrt(np.mean((actual - forecast) ** 2))),
            "actual_min": float(actual.min()), "actual_max": float(actual.max()),
            "point_profit_eur": point_profit, "point_gross_revenue_eur": point_gross, "point_degradation_eur": point_degradation,
            "oracle_profit_eur": oracle_profit, "oracle_gross_revenue_eur": oracle_gross, "oracle_degradation_eur": oracle_degradation,
            "regret_eur": oracle_profit - point_profit,
            "point_throughput_mwh": float(np.sum(point["charge_mw"] + point["discharge_mw"])),
            "oracle_throughput_mwh": float(np.sum(oracle["charge_mw"] + oracle["discharge_mw"])),
            "point_max_constraint_residual": point_residual, "oracle_max_constraint_residual": oracle_residual,
        })
    hourly = pd.DataFrame(rows_hourly)
    daily = pd.DataFrame(rows_daily).set_index("date").sort_index()
    if hourly.empty or np.allclose(hourly["forecast_price_eur_mwh"], 0):
        raise AssertionError(f"Missing or all-zero forecast output for {market}")
    hourly.to_csv(output_dir / f"DEC-01_{market}_hourly_actual_forecast_dispatch.csv", index=False)
    daily.to_csv(output_dir / f"DEC-01_{market}_daily_metrics.csv")
    oracle_total = float(daily["oracle_profit_eur"].sum())
    point_total = float(daily["point_profit_eur"].sum())
    metrics = {
        "market": market, "model": MODEL_NAME, "oracle_model": ORACLE_NAME,
        "days": int(len(daily)), "hours": int(len(hourly)),
        "forecast_mae_eur_mwh": float(np.mean(np.abs(hourly["actual_price_eur_mwh"] - hourly["forecast_price_eur_mwh"]))),
        "forecast_rmse_eur_mwh": float(np.sqrt(np.mean((hourly["actual_price_eur_mwh"] - hourly["forecast_price_eur_mwh"]) ** 2))),
        "forecast_wmape": float(np.sum(np.abs(hourly["actual_price_eur_mwh"] - hourly["forecast_price_eur_mwh"])) / np.sum(np.abs(hourly["actual_price_eur_mwh"]))),
        "point_total_realized_profit_eur": point_total,
        "oracle_total_profit_eur": oracle_total,
        "total_regret_eur": float(daily["regret_eur"].sum()),
        "mean_daily_regret_eur": float(daily["regret_eur"].mean()),
        "oracle_revenue_gap_fraction": float((oracle_total - point_total) / oracle_total) if oracle_total else None,
        "point_mean_daily_profit_eur": float(daily["point_profit_eur"].mean()),
        "point_5pct_daily_profit_eur": float(daily["point_profit_eur"].quantile(0.05)),
        "point_negative_profit_days": int((daily["point_profit_eur"] < 0).sum()),
        "max_constraint_residual": float(max(daily["point_max_constraint_residual"].max(), daily["oracle_max_constraint_residual"].max())),
        "oracle_nonnegative_every_day": bool((daily["oracle_profit_eur"] >= -TOL).all()),
        "oracle_dominates_point_every_day": bool((daily["oracle_profit_eur"] + TOL >= daily["point_profit_eur"]).all()),
        "selected_cases": {k: (str(v.date()) if v is not None else None) for k, v in select_cases(daily).items()},
    }
    figures = plot_cases(hourly, daily, market, output_dir / "figures")
    return hourly, daily, metrics, figures


def main() -> None:
    import matplotlib.pyplot as plt
    root = Path(__file__).resolve().parents[2]
    panel_path = root / "data" / "processed" / "rep_04" / "core_forecast_decision_panel.parquet"
    output_dir = root / "experiments" / "DEC-01-point-milp-oracle" / "results"
    (output_dir / "figures").mkdir(parents=True, exist_ok=True)
    actual_hash = sha256(panel_path)
    if actual_hash != PANEL_SHA256:
        raise RuntimeError(f"Panel hash mismatch: {actual_hash}")
    battery = Battery()
    all_metrics, figures = {}, []
    for market in ("FR", "ES"):
        _, _, metrics, market_figures = run_market(panel_path, market, battery, output_dir)
        all_metrics[market] = metrics
        figures.extend([str(Path(path).relative_to(output_dir)) for path in market_figures])
    metrics_path = output_dir / "DEC-01_metrics.json"
    metrics_path.write_text(json.dumps({"experiment": "DEC-01", "markets": all_metrics}, indent=2), encoding="utf-8")
    try:
        git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    except (OSError, subprocess.SubprocessError):
        git_commit = None
    manifest = {
        "experiment": "DEC-01", "status_at_run": "running",
        "model_name": MODEL_NAME, "oracle_name": ORACLE_NAME,
        "reproduction_status": "own-panel decision baseline",
        "numeric_results": ["DEC-01_metrics.json", "DEC-01_FR_hourly_actual_forecast_dispatch.csv", "DEC-01_ES_hourly_actual_forecast_dispatch.csv", "DEC-01_FR_daily_metrics.csv", "DEC-01_ES_daily_metrics.csv"],
        "figures": figures, "input_panel": str(panel_path.relative_to(root)), "panel_sha256": actual_hash,
        "battery": asdict(battery), "test_window": ["2023-01-01T00:00:00Z", "2023-12-31T23:00:00Z"],
        "code_sha256": sha256(Path(__file__)), "git_commit": git_commit,
        "environment": {"python": sys.version, "platform": platform.platform(), "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__, "matplotlib": plt.matplotlib.__version__},
        "units": {"price": "EUR/MWh", "power": "MW", "energy": "MWh", "profit": "EUR"},
        "inverse_scaling": "none; prices remain in source EUR/MWh",
    }
    (output_dir / "DEC-01_result_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"experiment": "DEC-01", "metrics": all_metrics}, indent=2))


if __name__ == "__main__":
    main()
