"""Annual 2 GW joint risk/feedback experiment with two frozen settlements."""
from __future__ import annotations

import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import sys
import time

import joblib
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
for folder in ("mech_05", "dec_01", "dec_03", "dec_04", "dec_05", "model_01"):
    sys.path.insert(0, str(ROOT / "code" / folder))
import run_dependence_experiment as dep
import evaluate_independent_response as independent
from dependence import (delivery_correlation, expected_shortfall_loss,
                        marginal_samples, paired_intervals, rearrange)
from market_day_samples import MARKET_TIMEZONES
from run_dec01 import Battery, constraint_residual
from run_dec03 import optimize_cvar
from joint_optimizer import nonlinear_bid, objective, solve_quadratic

SOURCE = ROOT / "experiments/DEC-04-spqc-price-maker-bidding/results/local_day_revision_20261006/power_2000mw"
TREE = ROOT / "experiments/DEC-05-independent-response/results/rolling_20261006/models"
DEPENDENCE = ROOT / "experiments/MECH-05-dependence-selection/results/annual_20261023"
POWER = 2000.
_CACHE = {}


class SavedCurve:
    def __init__(self, group):
        group = group.sort_values("residual_demand_mw")
        self.grid = group.residual_demand_mw.to_numpy()
        self.values = group.epqc_eur_mwh.to_numpy()
        self.function = PchipInterpolator(self.grid, self.values, extrapolate=False)

    def predict(self, values):
        return self.function(np.clip(values, self.grid[0], self.grid[-1]))


def initialize():
    threadpool_limits(1)
    dep.initialize()
    _CACHE["selection"] = pd.read_csv(DEPENDENCE / "selection_scores.csv")
    for market in ("FR", "ES"):
        bids = pd.read_csv(SOURCE / f"{market}_hourly_bids.csv")
        bids = bids[bids.policy.eq("price_taker")].sort_values(["delivery_date", "period"])
        _CACHE[(market, "bids")] = {pd.Timestamp(day): g.reset_index(drop=True)
            for day, g in bids.groupby("delivery_date", sort=True)}
        curves = pd.read_csv(SOURCE / f"{market}_epqc_curves.csv")
        _CACHE[(market, "curves")] = {key: SavedCurve(g)
            for key, g in curves.groupby(["origin", "working_day", "delivery_hour"])}
        _, features, _ = independent.features(market)
        _CACHE[(market, "features")] = features


def month_job(job):
    market, month, output, smoke_days = job
    origin = pd.Timestamp(month)
    start = time.monotonic()
    corr, _, selected_alpha, _ = dep.choose_correlations("Chronos-2-LoRA", market, origin)
    expected_selection = _CACHE["selection"]
    selected = expected_selection[expected_selection.market.eq(market)
        & expected_selection.model.eq("Chronos-2-LoRA") & expected_selection.origin.eq(str(origin.date()))]
    if selected.empty:
        raise ValueError("Missing frozen MECH-05 selection")
    alpha = selected.sort_values(["profit_crps", "alpha"]).iloc[0].alpha
    if alpha != selected_alpha:
        raise AssertionError("Selector changed between experiments")
    tree_path = TREE / f"{market}_{origin:%Y-%m}.joblib"
    tree = joblib.load(tree_path)
    curves = _CACHE[(market, "curves")]
    dates = [d for d in dep._CACHE[(market, "dates")] if d.to_period("M") == origin.to_period("M")]
    if smoke_days:
        dates = dates[:smoke_days]
    rows, hourly, traces = [], [], []
    for day in dates:
        group = dep._CACHE[(market, "Chronos-2-LoRA")][day]
        bid = _CACHE[(market, "bids")][day]
        if len(bid) != len(group) or not np.array_equal(bid.period, np.arange(len(group))):
            raise AssertionError("Archived portfolio input does not match local delivery periods")
        np.testing.assert_allclose(group.actual, bid.observed_price_eur_mwh, atol=1e-4, rtol=0.)
        index = pd.DatetimeIndex(group.timestamp_utc)
        hours = index.tz_convert(MARKET_TIMEZONES[market]).hour
        working = int(day.dayofweek < 5)
        day_curves = [curves[(str(origin.date()), working, int(hour))] for hour in hours]
        load = bid.load_forecast_mw.to_numpy()
        actual_load = bid.load_actual_mw.to_numpy()
        actual_price = group.actual.to_numpy()
        anchors = np.array([c.predict(np.array([v]))[0] for c, v in zip(day_curves, load)])

        def delta_function(normalised_net):
            shifted = np.array([c.predict(np.array([v-POWER*x]))[0]
                for c, v, x in zip(day_curves, load, normalised_net)])
            return shifted-anchors

        linear_slope = np.minimum((delta_function(np.ones(len(group)))-delta_function(-np.ones(len(group))))/2, 0.)
        margins = marginal_samples(group[["q10", "q50", "q90"]].to_numpy(), dep.COUNT)
        normals = np.random.default_rng(dep.SEED+int(day.strftime("%Y%m%d"))+(1000 if market == "ES" else 0)).normal(size=margins.shape)
        candidates = {
            "legacy": dep._CACHE["legacy"][market][len(group)],
            "profit_selected": delivery_correlation((1-alpha)*np.eye(24)+alpha*corr, hours),
        }
        neutral_schedules = {}
        for arm, correlation in candidates.items():
            samples = rearrange(margins, correlation, normals)
            for weight in (0., .5):
                if not weight and neutral_schedules:
                    schedules = neutral_schedules
                    current_trace = []
                else:
                    taker = optimize_cvar(samples, weight, Battery())
                    taker["solver_status"] = "optimal_MILP"
                    linear = solve_quadratic(samples, np.zeros(len(group)), linear_slope, weight)
                    # Both neutral and risk-weighted EPQC start at the corresponding
                    # linear policy; exact EPQC objective decides accepted steps.
                    nonlinear, current_trace = nonlinear_bid(samples, delta_function, weight, linear)
                    schedules = dict(price_taker=taker, linear_pqc=linear, nonlinear_epqc=nonlinear)
                    if not weight:
                        neutral_schedules = schedules
                for trace in current_trace:
                    traces.append(dict(market=market, date=str(day.date()), arm=arm, risk_weight=weight, **trace))
                for policy, schedule in schedules.items():
                    physical = constraint_residual(schedule, Battery())
                    if physical > 2e-5:
                        raise AssertionError(f"Exclusive dispatch infeasible: {physical}")
                    charge, discharge = schedule["charge_mw"], schedule["discharge_mw"]
                    net = POWER*(discharge-charge)
                    cost = 5.*POWER*np.sum(charge+discharge)
                    gross = float(actual_price@net)
                    primary_delta = np.array([c.predict(np.array([v-x]))[0]-c.predict(np.array([v]))[0]
                        for c, v, x in zip(day_curves, actual_load, net)])
                    features = _CACHE[(market, "features")].loc[index]
                    np.testing.assert_allclose(features.residual_demand_mw, actual_load, atol=1e-5, rtol=0.)
                    _, tree_delta = independent.prices(tree, features, actual_price, net)
                    impact = {"primary": primary_delta, "independent_gbt": tree_delta}
                    hypothetical = delta_function(discharge-charge) if policy == "nonlinear_epqc" else (
                        linear_slope*(discharge-charge) if policy == "linear_pqc" else np.zeros(len(group)))
                    expected = samples@(discharge-charge)+hypothetical@(discharge-charge)-cost/POWER
                    for response, price_delta in impact.items():
                        impact_cost = -float(price_delta@net)
                        if impact_cost < -1e-4:
                            raise AssertionError("Monotone price feedback increases execution revenue")
                        rows.append(dict(market=market, date=str(day.date()), arm=arm, risk_weight=weight,
                            policy=policy, settlement=response, power_mw=POWER, periods=len(group),
                            realised_profit_eur=gross-cost-impact_cost,
                            gross_no_impact_eur=gross, throughput_cost_eur=float(cost),
                            impact_cost_eur=impact_cost,
                            throughput_mwh=float(POWER*np.sum(charge+discharge)),
                            expected_profit_eur=float(POWER*expected.mean()),
                            expected_cvar_loss_eur=float(POWER*expected_shortfall_loss(-expected)),
                            physical_residual=physical,
                            solver_status=schedule.get("solver_status", "feasible_incumbent"),
                            trust_converged=schedule.get("trust_converged", True)))
                    for period, timestamp in enumerate(index):
                        hourly.append(dict(market=market, date=str(day.date()), arm=arm, risk_weight=weight,
                            policy=policy, timestamp_utc=str(timestamp), period=period,
                            charge_mw=POWER*charge[period], discharge_mw=POWER*discharge[period],
                            soc_mwh=POWER*schedule["soc_mwh"][period], net_offer_mw=net[period],
                            observed_price_eur_mwh=actual_price[period], primary_delta=primary_delta[period],
                            independent_delta=tree_delta[period]))
    stem = Path(output)/"monthly"/f"{market}_{origin:%Y-%m}"
    pd.DataFrame(rows).to_csv(stem.with_suffix(".csv"), index=False)
    pd.DataFrame(hourly).to_csv(stem.with_name(stem.name+"_hourly.csv"), index=False)
    pd.DataFrame(traces).to_csv(stem.with_name(stem.name+"_trace.csv"), index=False)
    return dict(market=market, month=str(origin.date()), days=len(dates),
                seconds=round(time.monotonic()-start, 2), profit_alpha=float(alpha))


def summarize(output):
    files = [p for p in (output/"monthly").glob("*.csv") if not p.stem.endswith(("_hourly", "_trace"))]
    daily = pd.concat([pd.read_csv(p) for p in sorted(files)], ignore_index=True)
    daily.to_csv(output/"daily_metrics.csv", index=False)
    summary, contrasts = [], []
    for keys, group in daily.groupby(["market", "arm", "risk_weight", "policy", "settlement"]):
        profits = group.realised_profit_eur.to_numpy()
        summary.append(dict(zip(["market", "arm", "risk_weight", "policy", "settlement"], keys),
            days=len(group), mean_profit_eur_day=float(profits.mean()),
            p5_profit_eur_day=float(np.quantile(profits, .05)),
            lower5_profit_eur_day=-expected_shortfall_loss(-profits), negative_days=int((profits < -1e-6).sum()),
            mean_gross_no_impact_eur=float(group.gross_no_impact_eur.mean()),
            mean_throughput_cost_eur=float(group.throughput_cost_eur.mean()),
            mean_impact_cost_eur=float(group.impact_cost_eur.mean()),
            mean_throughput_mwh=float(group.throughput_mwh.mean()),
            nonconverged_days=int((~group.trust_converged.astype(bool)).sum()),
            max_physical_residual=float(group.physical_residual.max())))
    for (market, arm, response), group in daily.groupby(["market", "arm", "settlement"]):
        pivot = group.pivot(index="date", columns=["policy", "risk_weight"], values="realised_profit_eur").sort_index()
        for policy in ("price_taker", "linear_pqc", "nonlinear_epqc"):
            contrasts.append(dict(market=market, arm=arm, settlement=response, contrast="risk_effect",
                policy=policy, risk_weight=.5,
                **paired_intervals(pivot.index, pivot[(policy, 0.)], pivot[(policy, .5)])))
        for weight in (0., .5):
            for policy in ("linear_pqc", "nonlinear_epqc"):
                contrasts.append(dict(market=market, arm=arm, settlement=response, contrast="feedback_effect",
                    policy=policy, risk_weight=weight,
                    **paired_intervals(pivot.index, pivot[("price_taker", weight)], pivot[(policy, weight)])))
        for policy in ("linear_pqc", "nonlinear_epqc"):
            a = pivot[("price_taker", .5)]-pivot[("price_taker", 0.)]
            b = pivot[(policy, .5)]-pivot[(policy, 0.)]
            intervals = paired_intervals(pivot.index, a, b)
            # P5 of daily differences is not a difference-in-differences of P5.
            contrasts.append(dict(market=market, arm=arm, settlement=response,
                contrast="mean_risk_feedback_interaction", policy=policy, risk_weight=.5,
                **{k: v for k, v in intervals.items() if not k.startswith("p5_")}))
    for (market, response, policy, weight), group in daily.groupby(["market", "settlement", "policy", "risk_weight"]):
        pivot = group.pivot(index="date", columns="arm", values="realised_profit_eur").sort_index()
        contrasts.append(dict(market=market, arm="profit_selected_vs_legacy", settlement=response,
            contrast="dependence_effect", policy=policy, risk_weight=weight,
            **paired_intervals(pivot.index, pivot.legacy, pivot.profit_selected)))
    pd.DataFrame(summary).to_csv(output/"annual_summary.csv", index=False)
    pd.DataFrame(contrasts).to_csv(output/"paired_changes.csv", index=False)
    neutral = daily[daily.risk_weight.eq(0)].pivot(index=["market", "date", "policy", "settlement"], columns="arm", values="realised_profit_eur")
    if not np.allclose(neutral.legacy, neutral.profit_selected, atol=1e-5, rtol=0):
        raise AssertionError("Risk-neutral schedules changed across identical margins")
    if not np.allclose(daily.realised_profit_eur,
        daily.gross_no_impact_eur-daily.throughput_cost_eur-daily.impact_cost_eur, atol=1e-7):
        raise AssertionError("Settlement decomposition does not close")
    return dict(rows=len(daily), max_normalised_physical_residual=float(daily.physical_residual.max()),
                nonconverged_schedule_rows=int((~daily.trust_converged.astype(bool)).sum()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--smoke-days", type=int)
    parser.add_argument("--months", nargs="+", default=[f"2023-{m:02}" for m in range(1, 13)])
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a new output directory")
    args.output.mkdir(parents=True)
    (args.output/"monthly").mkdir()
    sources = [Path(__file__), Path(__file__).with_name("joint_optimizer.py"),
        ROOT/"experiments/DEC-06-joint-risk-feedback/protocol.md", DEPENDENCE/"manifest.json",
        DEPENDENCE/"selection_scores.csv", ROOT/"code/dec_05/evaluate_independent_response.py"]
    sources += list(TREE.glob("*.joblib"))
    sources += [SOURCE/f"{m}_{stem}.csv" for m in ("FR", "ES") for stem in ("hourly_bids", "epqc_curves")]
    manifest = dict(status="running", experiment="DEC-06", power_mw=POWER,
        risk_weights=[0., .5], scenario_count=dep.COUNT, smoke_days=args.smoke_days,
        started_unix=time.time(), input_sha256={str(p.relative_to(ROOT)): dep.sha(p) for p in sources}, jobs=[])
    path = args.output/"manifest.json"
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    try:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize) as executor:
            futures = [executor.submit(month_job, (m, month, str(args.output), args.smoke_days))
                       for m in ("FR", "ES") for month in args.months]
            for future in as_completed(futures):
                result = future.result()
                manifest["jobs"].append(result)
                path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
                print(json.dumps(result), flush=True)
        manifest.update(summarize(args.output))
        manifest["status"] = "completed_smoke" if args.smoke_days else "completed"
    except Exception as exc:
        manifest["status"], manifest["error"] = "failed", repr(exc)
        raise
    finally:
        manifest["elapsed_seconds"] = time.time()-manifest["started_unix"]
        path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in manifest.items() if k not in ("input_sha256", "jobs")}), flush=True)


if __name__ == "__main__":
    main()
