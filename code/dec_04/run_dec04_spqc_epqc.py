"""Applied Energy style SPQC/EPQC price-maker storage bidding for FR and ES."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cvxpy as cp
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.stats import qmc
from sklearn.isotonic import IsotonicRegression


ROOT = Path(__file__).resolve().parents[2]
MARKET_PANEL = ROOT / "data/processed/entsoe_market_hourly_panel.parquet"
PREDICTIONS = ROOT / "experiments/MODEL-01-deep-probabilistic-baseline/results/modern_probability/calibrated_correction_20260918/chronos2_lora_rolling_2023"
OUT = ROOT / "experiments/DEC-04-spqc-price-maker-bidding/results/full_year_2023"
SEED = 20260918
SCENARIOS = 20
TIMEZONES = {"FR": "Europe/Paris", "ES": "Europe/Madrid"}


@dataclass(frozen=True)
class Battery:
    power_mw: float = 120.0
    capacity_mwh: float = 120.0
    charge_efficiency: float = 0.95
    discharge_efficiency: float = 0.95
    degradation_eur_per_mwh: float = 5.0
    initial_soc_mwh: float = 0.0
    terminal_soc_mwh: float = 0.0


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class EPQCCurve:
    def __init__(self, demand: np.ndarray, price: np.ndarray):
        demand = np.asarray(demand, float)
        price = np.asarray(price, float)
        finite = np.isfinite(demand) & np.isfinite(price)
        demand, price = demand[finite], price[finite]
        lower, upper = np.quantile(demand, [0.005, 0.995])
        keep = (demand >= lower) & (demand <= upper)
        demand, price = demand[keep], price[keep]
        self.grid = np.linspace(lower, upper, 401)

        # Eq. (22): the EPQC is the conditional expectation implied by the
        # joint demand-price density. A Gaussian product kernel gives the
        # Nadaraya-Watson conditional mean on a dense residual-demand grid.
        bandwidth = 1.06 * np.std(demand, ddof=1) * len(demand) ** (-1.0 / 5.0)
        bandwidth = max(float(bandwidth), 3.0 * float(self.grid[1] - self.grid[0]))
        distance = (self.grid[:, None] - demand[None, :]) / bandwidth
        weights = np.exp(-0.5 * np.square(distance))
        raw_expectation = (weights @ price) / np.maximum(weights.sum(axis=1), 1e-12)

        # Accepted zero-price supply must not increase the clearing price.
        # Equivalently, expected price is non-decreasing in residual demand.
        monotone = IsotonicRegression(increasing=True, out_of_bounds="clip")
        self.values = monotone.fit_transform(self.grid, raw_expectation)
        self.interpolator = PchipInterpolator(self.grid, self.values, extrapolate=False)
        fitted = self.predict(demand)
        self.residual_sd = float(np.std(price - fitted, ddof=1))
        self.bandwidth_mw = bandwidth

    def predict(self, residual_demand: np.ndarray) -> np.ndarray:
        values = np.clip(np.asarray(residual_demand, float), self.grid[0], self.grid[-1])
        return np.asarray(self.interpolator(values), float)


def add_delivery_coordinates(frame: pd.DataFrame, market: str) -> pd.DataFrame:
    out = frame.copy()
    utc = pd.to_datetime(out["timestamp_utc"], utc=True)
    local = utc.dt.tz_convert(TIMEZONES[market])
    out["delivery_date"] = local.dt.tz_localize(None).dt.normalize()
    out["working_day"] = (local.dt.dayofweek < 5).astype(int)
    out["delivery_quarter"] = local.dt.quarter
    out["delivery_hour"] = local.dt.hour
    out["period"] = out.groupby("delivery_date", sort=False).cumcount()
    return out


def expected_delivery_timestamps(day: pd.Timestamp, market: str) -> pd.DatetimeIndex:
    day = pd.Timestamp(day).normalize()
    start = day.tz_localize(TIMEZONES[market])
    end = (day + pd.Timedelta(days=1)).tz_localize(TIMEZONES[market])
    return pd.date_range(start, end, freq="h", inclusive="left").tz_convert("UTC")


def fit_curves(history: pd.DataFrame) -> dict[tuple[int, int], EPQCCurve]:
    curves = {}
    for (working, hour), group in history.groupby(["working_day", "delivery_hour"]):
        valid = group[["net_load_actual_mw", "price_da_eur_mwh"]].dropna()
        if len(valid) >= 15:
            curves[(int(working), int(hour))] = EPQCCurve(
                valid.net_load_actual_mw.to_numpy(), valid.price_da_eur_mwh.to_numpy()
            )
    return curves


def error_pools(history: pd.DataFrame) -> dict[tuple[int, int], np.ndarray]:
    pools = {}
    history = history.assign(error=history.net_load_actual_mw - history.net_load_forecast_mw)
    for key, group in history.groupby(["working_day", "delivery_hour"]):
        values = group.error.dropna().to_numpy(float)
        if len(values) >= 15:
            pools[(int(key[0]), int(key[1]))] = np.sort(values)
    return pools


def demand_scenarios(
    forecast: np.ndarray,
    working: int,
    hours: np.ndarray,
    pools: dict[tuple[int, int], np.ndarray],
    seed: int,
) -> np.ndarray:
    horizon = len(forecast)
    sampler = qmc.LatinHypercube(d=horizon, seed=seed)
    uniforms = sampler.random(SCENARIOS)
    scenarios = np.empty_like(uniforms)
    for period, hour in enumerate(hours):
        pool = pools[(working, int(hour))]
        idx = np.minimum((uniforms[:, period] * len(pool)).astype(int), len(pool) - 1)
        scenarios[:, period] = forecast[period] + pool[idx]
    return scenarios


def epqc_prices(
    x: np.ndarray,
    load_scenarios: np.ndarray,
    load_forecast: np.ndarray,
    base_price: np.ndarray,
    working: int,
    hours: np.ndarray,
    curves: dict[tuple[int, int], EPQCCurve],
) -> np.ndarray:
    prices = np.empty_like(load_scenarios)
    for period in range(len(x)):
        curve = curves[(working, int(hours[period]))]
        anchor = float(curve.predict(np.array([load_forecast[period]]))[0])
        prices[:, period] = base_price[period] + curve.predict(
            load_scenarios[:, period] - x[period]
        ) - anchor
    return prices


def epqc_slope(
    x: np.ndarray,
    load_scenarios: np.ndarray,
    load_forecast: np.ndarray,
    base_price: np.ndarray,
    working: int,
    hours: np.ndarray,
    curves: dict[tuple[int, int], EPQCCurve],
    delta: float = 5.0,
) -> tuple[np.ndarray, np.ndarray]:
    current = epqc_prices(x, load_scenarios, load_forecast, base_price,
                          working, hours, curves)
    shifted = epqc_prices(x + delta, load_scenarios, load_forecast, base_price,
                          working, hours, curves)
    slope = np.minimum((shifted - current) / delta, 0.0)
    return current, slope


def counterfactual_prices(
    x: np.ndarray,
    actual_load: np.ndarray,
    actual_price: np.ndarray,
    working: int,
    hours: np.ndarray,
    curves: dict[tuple[int, int], EPQCCurve],
) -> np.ndarray:
    prices = np.empty(len(x))
    for period in range(len(x)):
        curve = curves[(working, int(hours[period]))]
        prices[period] = actual_price[period] + (
            curve.predict(np.array([actual_load[period] - x[period]]))[0]
            - curve.predict(np.array([actual_load[period]]))[0]
        )
    return prices


def solve_price_taker(base_price: np.ndarray, battery: Battery) -> dict[str, np.ndarray]:
    zeros = np.zeros(len(base_price))
    return solve_local_qp(zeros, base_price, zeros, battery.power_mw, battery)


def solve_linear_pqc(
    load_scenarios: np.ndarray,
    load_forecast: np.ndarray,
    base_price: np.ndarray,
    working: int,
    hours: np.ndarray,
    curves: dict[tuple[int, int], EPQCCurve],
    battery: Battery,
) -> dict[str, np.ndarray]:
    zeros = np.zeros(len(base_price))
    low = epqc_prices(-np.full(len(base_price), battery.power_mw), load_scenarios,
                      load_forecast, base_price, working, hours, curves).mean(axis=0)
    high = epqc_prices(np.full(len(base_price), battery.power_mw), load_scenarios,
                       load_forecast, base_price, working, hours, curves).mean(axis=0)
    slope = np.minimum((high - low) / (2.0 * battery.power_mw), 0.0)
    intercept = epqc_prices(zeros, load_scenarios, load_forecast, base_price,
                            working, hours, curves).mean(axis=0)
    return solve_local_qp(zeros, intercept, slope, battery.power_mw, battery)


def solve_local_qp(
    x0: np.ndarray,
    g0: np.ndarray,
    slope: np.ndarray,
    radius: float,
    battery: Battery,
) -> dict[str, np.ndarray]:
    horizon = len(x0)
    charge = cp.Variable(horizon, nonneg=True)
    discharge = cp.Variable(horizon, nonneg=True)
    soc = cp.Variable(horizon + 1)
    x = discharge - charge
    constraints = [
        charge <= battery.power_mw,
        discharge <= battery.power_mw,
        charge + discharge <= battery.power_mw,
        soc[0] == battery.initial_soc_mwh,
        soc[horizon] == battery.terminal_soc_mwh,
        soc >= 0,
        soc <= battery.capacity_mwh,
        x - x0 <= radius,
        x0 - x <= radius,
    ]
    for period in range(horizon):
        constraints.append(
            soc[period + 1] == soc[period]
            + battery.charge_efficiency * charge[period]
            - discharge[period] / battery.discharge_efficiency
        )
    linear = g0 - slope * x0
    revenue = cp.sum(cp.multiply(slope, cp.square(x)) + cp.multiply(linear, x))
    degradation = battery.degradation_eur_per_mwh * cp.sum(charge + discharge)
    problem = cp.Problem(cp.Maximize(revenue - degradation), constraints)
    problem.solve(solver="CLARABEL", verbose=False)
    if problem.status not in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}:
        raise RuntimeError(f"trust-region QP failed: {problem.status}")
    return {
        "charge_mw": np.asarray(charge.value, float),
        "discharge_mw": np.asarray(discharge.value, float),
        "soc_mwh": np.asarray(soc.value[1:], float),
        "net_offer_mw": np.asarray(x.value, float),
    }


def true_objective(
    schedule: dict[str, np.ndarray], prices: np.ndarray, battery: Battery
) -> float:
    x = schedule["net_offer_mw"]
    return float(
        np.mean(np.sum(prices * x[None, :], axis=1))
        - battery.degradation_eur_per_mwh
        * np.sum(schedule["charge_mw"] + schedule["discharge_mw"])
    )


def trust_region_bid(
    load_scenarios: np.ndarray,
    load_forecast: np.ndarray,
    base_price: np.ndarray,
    working: int,
    hours: np.ndarray,
    curves: dict[tuple[int, int], EPQCCurve],
    battery: Battery,
    max_iter: int = 30,
) -> tuple[dict[str, np.ndarray], list[dict]]:
    x0 = np.zeros(len(base_price))
    radius = battery.power_mw / 4.0
    accepted = None
    trace = []
    previous = None
    for iteration in range(1, max_iter + 1):
        scenario_g0, scenario_slope = epqc_slope(
            x0, load_scenarios, load_forecast, base_price, working, hours, curves
        )
        g0 = scenario_g0.mean(axis=0)
        slope = scenario_slope.mean(axis=0)
        candidate = solve_local_qp(x0, g0, slope, radius, battery)
        x1 = candidate["net_offer_mw"]
        actual_prices = epqc_prices(
            x1, load_scenarios, load_forecast, base_price, working, hours, curves
        )
        linear_prices = scenario_g0 + scenario_slope * (x1 - x0)[None, :]
        denom = np.maximum(np.abs(actual_prices), 1.0)
        approximation_error = float(np.max(np.abs(actual_prices - linear_prices) / denom))
        objective = true_objective(candidate, actual_prices, battery)
        accepted_step = approximation_error <= 0.20
        if accepted_step:
            x0 = x1
            accepted = candidate
            if approximation_error <= 0.01:
                radius = min(2.0 * radius, battery.power_mw)
        else:
            radius = max(radius / 2.0, 0.25)
        trace.append({
            "iteration": iteration,
            "objective_eur": objective,
            "approximation_error": approximation_error,
            "radius_mw": radius,
            "accepted": accepted_step,
            "maximum_slope": float(slope.max()),
            "minimum_slope": float(slope.min()),
        })
        if accepted_step and previous is not None:
            if abs(objective - previous) / max(abs(previous), 1.0) <= 1e-4:
                break
        if accepted_step:
            previous = objective
    if accepted is None:
        raise RuntimeError("trust-region method accepted no iterate")
    return accepted, trace


def constraint_residual(schedule: dict[str, np.ndarray], battery: Battery) -> float:
    charge, discharge = schedule["charge_mw"], schedule["discharge_mw"]
    soc = schedule["soc_mwh"]
    previous = np.r_[battery.initial_soc_mwh, soc[:-1]]
    dynamics = soc - previous - battery.charge_efficiency * charge + discharge / battery.discharge_efficiency
    return float(max(
        np.abs(dynamics).max(), abs(soc[-1] - battery.terminal_soc_mwh),
        max(0.0, -soc.min()), max(0.0, soc.max() - battery.capacity_mwh),
        max(0.0, (charge + discharge).max() - battery.power_mw),
    ))


def load_market_data(market: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    panel = pd.read_parquet(MARKET_PANEL)
    panel = panel.loc[panel.zone.eq(market), [
        "timestamp_utc", "price_da_eur_mwh", "load_actual_mw", "load_forecast_mw",
        "generation_B16_mw", "generation_B18_mw", "generation_B19_mw",
    ]].sort_values("timestamp_utc")
    panel["renewable_actual_mw"] = panel[
        ["generation_B16_mw", "generation_B18_mw", "generation_B19_mw"]
    ].fillna(0.0).sum(axis=1)
    panel["renewable_forecast_mw"] = panel.renewable_actual_mw.shift(168)
    panel["load_actual_mw"] = panel.load_actual_mw.interpolate(limit=2, limit_direction="both")
    panel["load_forecast_mw"] = panel.load_forecast_mw.interpolate(limit=2, limit_direction="both")
    panel["net_load_actual_mw"] = panel.load_actual_mw - panel.renewable_actual_mw
    panel["net_load_forecast_mw"] = panel.load_forecast_mw - panel.renewable_forecast_mw
    panel = add_delivery_coordinates(panel, market)
    predictions = pd.read_csv(PREDICTIONS / f"{market}_predictions_calibrated.csv")
    predictions["timestamp_utc"] = pd.to_datetime(predictions.timestamp_utc, utc=True)
    return panel, predictions


def run_market(
    market: str,
    battery: Battery,
    output_dir: Path,
    limit_days: int | None = None,
) -> dict:
    panel, predictions = load_market_data(market)
    curve_rows = []

    test = panel.loc[panel.delivery_date.ge("2023-01-01")
                     & panel.delivery_date.lt("2024-01-01")].merge(
        predictions[["timestamp_utc", "date", "hour", "actual", "q50"]],
        on="timestamp_utc", how="inner"
    )
    dates = sorted(test.delivery_date.unique())
    if limit_days:
        dates = dates[:limit_days]
    daily_rows, hourly_rows, traces = [], [], []
    curve_cache: dict[tuple[int, int], tuple[dict, dict]] = {}
    for day_index, day in enumerate(dates):
        frame = test.loc[test.delivery_date.eq(day)].sort_values("timestamp_utc")
        horizon = len(frame)
        working = int(frame.working_day.iloc[0])
        hours = frame.delivery_hour.to_numpy(int)
        expected = expected_delivery_timestamps(day, market)
        if not pd.DatetimeIndex(frame.timestamp_utc).equals(expected) or not np.isfinite(
            frame[["net_load_actual_mw", "net_load_forecast_mw", "actual", "q50"]]
        ).all().all():
            continue
        month_key = (pd.Timestamp(day).year, pd.Timestamp(day).month)
        if month_key not in curve_cache:
            origin_local = pd.Timestamp(*month_key, 1, tz=TIMEZONES[market])
            origin_utc = origin_local.tz_convert("UTC")
            history = panel.loc[
                panel.timestamp_utc.ge(origin_utc - pd.Timedelta(days=180))
                & panel.timestamp_utc.lt(origin_utc)
            ].dropna(subset=["net_load_actual_mw", "net_load_forecast_mw", "price_da_eur_mwh"])
            curves = fit_curves(history)
            pools = error_pools(history)
            curve_cache[month_key] = (curves, pools)
            for (curve_working, hour), curve in curves.items():
                for demand, price in zip(curve.grid, curve.values):
                    curve_rows.append({
                        "market": market, "origin": origin_local.date().isoformat(),
                        "working_day": curve_working, "delivery_hour": hour,
                        "residual_demand_mw": demand, "epqc_eur_mwh": price,
                        "spqc_residual_sd_eur_mwh": curve.residual_sd,
                        "kernel_bandwidth_mw": curve.bandwidth_mw,
                    })
        curves, pools = curve_cache[month_key]
        if any((working, int(hour)) not in curves
               or (working, int(hour)) not in pools for hour in hours):
            continue
        forecast_load = frame.net_load_forecast_mw.to_numpy(float)
        actual_load = frame.net_load_actual_mw.to_numpy(float)
        actual_price = frame.actual.to_numpy(float)
        q50 = frame.q50.to_numpy(float)
        load_sims = demand_scenarios(
            forecast_load, working, hours, pools, SEED + day_index)
        nonlinear, trace = trust_region_bid(
            load_sims, forecast_load, q50, working, hours, curves, battery)
        linear = solve_linear_pqc(
            load_sims, forecast_load, q50, working, hours, curves, battery)
        price_taker = solve_price_taker(q50, battery)
        oracle, _ = trust_region_bid(actual_load[None, :], actual_load, actual_price,
                                     working, hours, curves, battery)
        policies = {
            "nonlinear_epqc": nonlinear,
            "linear_pqc": linear,
            "price_taker": price_taker,
            "perfect_information_epqc": oracle,
        }
        for policy, schedule in policies.items():
            x = schedule["net_offer_mw"]
            settlement_price = counterfactual_prices(
                x, actual_load, actual_price, working, hours, curves)
            profit = float(np.sum(settlement_price * x)
                - battery.degradation_eur_per_mwh * np.sum(schedule["charge_mw"] + schedule["discharge_mw"]))
            no_impact_profit = float(np.sum(actual_price * x)
                - battery.degradation_eur_per_mwh * np.sum(schedule["charge_mw"] + schedule["discharge_mw"]))
            daily_rows.append({
                "market": market, "delivery_date": pd.Timestamp(day).date().isoformat(),
                "policy": policy, "periods": horizon, "profit_eur": profit,
                "no_impact_profit_eur": no_impact_profit,
                "estimated_market_impact_eur": profit - no_impact_profit,
                "throughput_mwh": float(np.sum(schedule["charge_mw"] + schedule["discharge_mw"])),
                "iterations": len(trace) if policy == "nonlinear_epqc" else np.nan,
                "constraint_residual": constraint_residual(schedule, battery),
            })
            for period in range(horizon):
                hourly_rows.append({
                    "market": market, "delivery_date": pd.Timestamp(day).date().isoformat(),
                    "policy": policy, "period": period,
                    "observed_price_eur_mwh": actual_price[period],
                    "settlement_price_eur_mwh": settlement_price[period],
                    "load_actual_mw": actual_load[period], "load_forecast_mw": forecast_load[period],
                    "charge_mw": schedule["charge_mw"][period],
                    "discharge_mw": schedule["discharge_mw"][period],
                    "net_offer_mw": x[period], "soc_mwh": schedule["soc_mwh"][period],
                })
        for item in trace:
            traces.append({"market": market, "delivery_date": pd.Timestamp(day).date().isoformat(), **item})
    daily = pd.DataFrame(daily_rows)
    hourly = pd.DataFrame(hourly_rows)
    trace_frame = pd.DataFrame(traces)
    pd.DataFrame(curve_rows).to_csv(output_dir / f"{market}_epqc_curves.csv", index=False)
    daily.to_csv(output_dir / f"{market}_daily_metrics.csv", index=False)
    hourly.to_csv(output_dir / f"{market}_hourly_bids.csv", index=False)
    trace_frame.to_csv(output_dir / f"{market}_trust_region_trace.csv", index=False)
    summaries = {}
    oracle_profit = daily.loc[daily.policy.eq("perfect_information_epqc")].set_index("delivery_date").profit_eur
    for policy, group in daily.groupby("policy"):
        aligned_oracle = group.delivery_date.map(oracle_profit)
        summaries[policy] = {
            "days": int(len(group)),
            "mean_profit_eur": float(group.profit_eur.mean()),
            "profit_p5_eur": float(group.profit_eur.quantile(0.05)),
            "mean_regret_eur": float((aligned_oracle.to_numpy() - group.profit_eur.to_numpy()).mean()),
            "mean_market_impact_eur": float(group.estimated_market_impact_eur.mean()),
            "maximum_constraint_residual": float(group.constraint_residual.max()),
        }
    summaries["nonlinear_epqc"]["mean_iterations"] = float(
        daily.loc[daily.policy.eq("nonlinear_epqc"), "iterations"].mean())
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--markets", nargs="+", default=["FR", "ES"])
    parser.add_argument("--limit-days", type=int)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    parser.add_argument("--power-mw", type=float, default=120.0)
    parser.add_argument("--capacity-mwh", type=float)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    battery = Battery(
        power_mw=args.power_mw,
        capacity_mwh=args.capacity_mwh if args.capacity_mwh is not None else args.power_mw,
    )
    summaries = {market: run_market(market, battery, args.output_dir, args.limit_days)
                 for market in args.markets}
    manifest = {
        "experiment": "DEC-04", "method": "SPQC/EPQC trust-region price-maker bidding",
        "reference": "Applied Energy 390 (2025) 125824", "markets": summaries,
        "battery": asdict(battery), "demand_scenarios": SCENARIOS, "seed": SEED,
        "market_panel_sha256": sha256(MARKET_PANEL), "prediction_model": "Chronos-2-probabilistic-LoRA",
        "prediction_manifest": str(PREDICTIONS / "manifest.json"), "code_sha256": sha256(Path(__file__)),
    }
    (args.output_dir / "DEC-04_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
