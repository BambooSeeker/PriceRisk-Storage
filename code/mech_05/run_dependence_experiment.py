"""Run frozen marginal-preserving dependence comparisons on saved forecasts."""
from __future__ import annotations

import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/model_01"))
sys.path.insert(0, str(ROOT / "code/dec_01"))
sys.path.insert(0, str(ROOT / "code/dec_03"))
import run_common_probability_decision as common
from market_day_samples import delivery_timestamps, MARKET_TIMEZONES
from run_dec01 import Battery, constraint_residual, optimize_dispatch, settlement
from run_dec03 import optimize_cvar
from dependence import (Z90, crps, delivery_correlation, energy_score,
                        expected_shortfall_loss, marginal_samples,
                        paired_intervals, rearrange, residual_correlation,
                        variogram_score)

GRAPH = ROOT / "experiments/ABL-MATCHED-20261006/results/matched_20261006"
PANEL = ROOT / "data/processed/rep_04/core_forecast_decision_panel.parquet"
MODELS = {
    "Chronos-2-LoRA": common.MODELS["Chronos-2-probabilistic-LoRA"],
    "TFT-inspired": common.MODELS["TFT-quantile"],
    "Graph-matched-full": GRAPH,
}
ARMS = ("independent", "legacy", "residual", "energy_selected", "profit_selected")
ALPHAS = (0., .25, .5, .75, 1.)
SEED, COUNT = 20261023, 365
_CACHE = {}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_path(model, market):
    if model == "Graph-matched-full":
        return GRAPH / f"{market}_full_predictions.csv"
    return MODELS[model] / f"{market}_predictions_calibrated.csv"


def read_frame(path):
    frame = pd.read_csv(path)
    frame["date"] = pd.to_datetime(frame.date).dt.tz_localize(None).dt.normalize()
    frame["timestamp_utc"] = pd.to_datetime(frame.timestamp_utc, utc=True)
    frame = frame.sort_values("timestamp_utc").reset_index(drop=True)
    if frame.timestamp_utc.duplicated().any():
        raise ValueError(f"Duplicate forecast timestamps: {path}")
    return frame


def valid_days(frame, market):
    result = {}
    for day, group in frame.groupby("date", sort=True):
        idx = pd.DatetimeIndex(group.timestamp_utc)
        if not idx.equals(delivery_timestamps(day, market)):
            raise ValueError(f"Incomplete local forecast day: {market} {day}")
        if not np.isfinite(group[["actual", "q10", "q50", "q90"]]).all().all():
            raise ValueError(f"Nonfinite forecast day: {market} {day}")
        result[day] = group.reset_index(drop=True)
    return result


def weekly_reference(panel, market):
    col = f"price_da_{market}"
    series = panel.set_index("timestamp_utc")[col].sort_index()
    prediction = series.shift(freq="7D").reindex(series.index)
    errors = series - prediction
    sigma = errors.shift(freq="24h").reindex(series.index).rolling("90D", min_periods=24*20).std()
    local = series.index.tz_convert(MARKET_TIMEZONES[market])
    frame = pd.DataFrame(dict(timestamp_utc=series.index,
        date=local.tz_localize(None).normalize(), actual=series.to_numpy(),
        q50=prediction.to_numpy(), q10=(prediction-Z90*sigma).to_numpy(),
        q90=(prediction+Z90*sigma).to_numpy()))
    frame = frame[frame.date.between("2022-06-01", "2022-12-31")]
    result = {}
    for day, group in frame.groupby("date", sort=True):
        if pd.DatetimeIndex(group.timestamp_utc).equals(delivery_timestamps(day, market)):
            if np.isfinite(group[["actual", "q10", "q50", "q90"]]).all().all():
                result[day] = group.reset_index(drop=True)
    return result


def clock_residual(group, market):
    local_hours = pd.DatetimeIndex(group.timestamp_utc).tz_convert(MARKET_TIMEZONES[market]).hour
    delta = group.actual.to_numpy() - group.q50.to_numpy()
    lower = np.maximum((group.q50-group.q10).to_numpy()/Z90, 1e-6)
    upper = np.maximum((group.q90-group.q50).to_numpy()/Z90, 1e-6)
    residual = delta / np.where(delta < 0, lower, upper)
    pooled = pd.Series(residual).groupby(local_hours).mean()
    return np.interp(np.arange(24), pooled.index, pooled.to_numpy())


def initialize():
    threadpool_limits(1)
    if common.sha256(PANEL) != common.PANEL_SHA256:
        raise ValueError("Frozen panel SHA256 mismatch")
    panel = pd.read_parquet(PANEL)
    panel.timestamp_utc = pd.to_datetime(panel.timestamp_utc, utc=True)
    _CACHE["legacy"] = {m: {h: common.complete_history_correlation(PANEL, m, h)
                              for h in (23, 24, 25)} for m in ("FR", "ES")}
    for market in ("FR", "ES"):
        _CACHE[(market, "reference")] = weekly_reference(panel, market)
        sources = {model: valid_days(read_frame(source_path(model, market)), market)
                   for model in MODELS}
        days = sorted(set.intersection(*(set(v) for v in sources.values())))
        for day in days:
            arrays = [v[day].actual.to_numpy() for v in sources.values()]
            for actual in arrays[1:]:
                np.testing.assert_allclose(actual, arrays[0], rtol=0, atol=1e-4)
        _CACHE[(market, "dates")] = days
        for model, values in sources.items():
            _CACHE[(market, model)] = values


def historical_pool(model, market, origin):
    pool = {day: group for day, group in _CACHE[(market, model)].items()
            if origin-pd.Timedelta(days=180) <= day < origin}
    sources = {day: "earlier_prospective_forecast" for day in pool}
    if model == "Graph-matched-full":
        folder = GRAPH / market / origin.strftime("%Y-%m") / "full"
        val = read_frame(folder / "validation_predictions_raw.csv")
        radius = json.loads((folder / "manifest.json").read_text())["validation_radius"]
        val["q10"], val["q90"] = val.q10_raw-radius, val.q90_raw+radius
        for day, group in valid_days(val, market).items():
            if day >= origin:
                raise ValueError("Validation target reaches test origin")
            pool[day] = group
            sources[day] = "current_checkpoint_validation"
    if len(pool) < 25:
        for day, group in _CACHE[(market, "reference")].items():
            if origin-pd.Timedelta(days=180) <= day < origin and day not in pool:
                pool[day] = group
                sources[day] = "weekly_naive_initialisation"
    dates = sorted(pool)
    if len(dates) < 25:
        raise ValueError(f"Insufficient historical days: {model} {market} {origin}")
    fit_dates, selection_dates = dates[:-10], dates[-10:]
    fit = np.stack([clock_residual(pool[day], market) for day in fit_dates])
    return pool, fit_dates, selection_dates, residual_correlation(fit), sources


def choose_correlations(model, market, origin):
    pool, fit_dates, selection_dates, corr, provenance = historical_pool(model, market, origin)
    rows = []
    score_sums = {alpha: {"energy": [], "profit": []} for alpha in ALPHAS}
    for day in selection_dates:
        group = pool[day]
        quantiles = group[["q10", "q50", "q90"]].to_numpy()
        margins = marginal_samples(quantiles, COUNT)
        normals = np.random.default_rng(SEED + int(day.strftime("%Y%m%d"))).normal(size=margins.shape)
        hours = pd.DatetimeIndex(group.timestamp_utc).tz_convert(MARKET_TIMEZONES[market]).hour
        schedule = optimize_dispatch(group.q50.to_numpy(), Battery())
        net = schedule["discharge_mw"] - schedule["charge_mw"]
        cost = 5.*np.sum(schedule["charge_mw"]+schedule["discharge_mw"])
        observed = group.actual.to_numpy()
        for alpha in ALPHAS:
            candidate = (1-alpha)*np.eye(24) + alpha*corr
            samples = rearrange(margins, delivery_correlation(candidate, hours), normals)
            score_sums[alpha]["energy"].append(energy_score(samples, observed))
            score_sums[alpha]["profit"].append(crps(samples@net-cost, observed@net-cost))
    for alpha in ALPHAS:
        rows.append(dict(market=market, model=model, origin=str(origin.date()), alpha=alpha,
            fit_days=len(fit_dates), selection_days=len(selection_dates),
            fit_start=str(fit_dates[0].date()), fit_end=str(fit_dates[-1].date()),
            selection_start=str(selection_dates[0].date()), selection_end=str(selection_dates[-1].date()),
            initialisation_days=sum(v == "weekly_naive_initialisation" for v in provenance.values()),
            energy_score=float(np.mean(score_sums[alpha]["energy"])),
            profit_crps=float(np.mean(score_sums[alpha]["profit"]))))
    energy_alpha = min(rows, key=lambda r: (r["energy_score"], r["alpha"]))["alpha"]
    profit_alpha = min(rows, key=lambda r: (r["profit_crps"], r["alpha"]))["alpha"]
    return corr, energy_alpha, profit_alpha, rows


def monthly_job(job):
    market, model, month, output, smoke_days = job
    origin = pd.Timestamp(month)
    start = time.monotonic()
    corr, energy_alpha, profit_alpha, selections = choose_correlations(model, market, origin)
    dates = [d for d in _CACHE[(market, "dates")] if d.to_period("M") == origin.to_period("M")]
    if smoke_days:
        dates = dates[:smoke_days]
    rows, hourly, audits = [], [], []
    for day in dates:
        group = _CACHE[(market, model)][day]
        q = group[["q10", "q50", "q90"]].to_numpy()
        actual = group.actual.to_numpy()
        margins = marginal_samples(q, COUNT)
        normals = np.random.default_rng(SEED + int(day.strftime("%Y%m%d")) + (1000 if market == "ES" else 0)).normal(size=margins.shape)
        hours = pd.DatetimeIndex(group.timestamp_utc).tz_convert(MARKET_TIMEZONES[market]).hour
        correlations = {
            "independent": np.eye(len(group)),
            "legacy": _CACHE["legacy"][market][len(group)],
            "residual": delivery_correlation(corr, hours),
            "energy_selected": delivery_correlation((1-energy_alpha)*np.eye(24)+energy_alpha*corr, hours),
            "profit_selected": delivery_correlation((1-profit_alpha)*np.eye(24)+profit_alpha*corr, hours),
        }
        neutral = optimize_dispatch(margins.mean(0), Battery())
        projection = optimize_dispatch(group.q50.to_numpy(), Battery())
        projected_net = projection["discharge_mw"] - projection["charge_mw"]
        projected_cost = 5.*np.sum(projection["charge_mw"]+projection["discharge_mw"])
        identical = {}
        for arm, correlation in correlations.items():
            samples = rearrange(margins, correlation, normals)
            marginal_error = float(np.max(np.abs(np.sort(samples, axis=0)-margins)))
            if marginal_error != 0.:
                raise AssertionError("Dependence changed finite marginals")
            scores = dict(energy_score=energy_score(samples, actual),
                          variogram_score=variogram_score(samples, actual),
                          projected_profit_crps=crps(samples@projected_net-projected_cost,
                                                    actual@projected_net-projected_cost))
            sample_hash = hashlib.sha256(samples.tobytes()).hexdigest()
            for weight in (0., .5):
                if not weight:
                    schedule = neutral
                elif sample_hash in identical:
                    schedule = identical[sample_hash]
                else:
                    schedule = optimize_cvar(samples, weight, Battery())
                    identical[sample_hash] = schedule
                charge, discharge = schedule["charge_mw"], schedule["discharge_mw"]
                net = discharge-charge
                cost = 5.*np.sum(charge+discharge)
                losses = -samples@net+cost
                residual = constraint_residual(schedule, Battery())
                if residual > 1e-6:
                    raise AssertionError(f"Physical infeasibility: {residual}")
                rows.append(dict(market=market, model=model, date=str(day.date()),
                    arm=arm, risk_weight=weight, periods=len(group), **scores,
                    realised_profit_eur=float(actual@net-cost),
                    expected_profit_eur=float(-losses.mean()),
                    cvar_loss_eur=expected_shortfall_loss(losses),
                    throughput_mwh=float(np.sum(charge+discharge)),
                    physical_residual=residual, marginal_max_error=marginal_error))
                for period, timestamp in enumerate(group.timestamp_utc):
                    hourly.append(dict(market=market, model=model, date=str(day.date()),
                        arm=arm, risk_weight=weight, period=period, timestamp_utc=str(timestamp),
                        charge_mw=float(charge[period]), discharge_mw=float(discharge[period]),
                        soc_mwh=float(schedule["soc_mwh"][period])))
            audits.append(dict(market=market, model=model, date=str(day.date()), arm=arm,
                periods=len(group), scenario_count=COUNT,
                normals_sha256=hashlib.sha256(normals.tobytes()).hexdigest(),
                scenarios_sha256=sample_hash, marginal_max_error=marginal_error,
                energy_selected_alpha=energy_alpha, profit_selected_alpha=profit_alpha))
    stem = Path(output) / "monthly" / f"{market}_{model}_{origin:%Y-%m}"
    pd.DataFrame(rows).to_csv(stem.with_suffix(".csv"), index=False)
    pd.DataFrame(hourly).to_csv(stem.with_name(stem.name+"_hourly.csv"), index=False)
    pd.DataFrame(audits).to_csv(stem.with_name(stem.name+"_audit.csv"), index=False)
    pd.DataFrame(selections).to_csv(stem.with_name(stem.name+"_selection.csv"), index=False)
    return dict(market=market, model=model, month=str(origin.date()), days=len(dates),
                seconds=round(time.monotonic()-start, 2), energy_alpha=energy_alpha,
                profit_alpha=profit_alpha)


def summarize(output):
    monthly = output / "monthly"
    files = [p for p in monthly.glob("*.csv") if not p.stem.endswith(("_hourly", "_audit", "_selection"))]
    daily = pd.concat([pd.read_csv(p) for p in sorted(files)], ignore_index=True)
    daily = daily.sort_values(["market", "model", "arm", "risk_weight", "date"])
    daily.to_csv(output / "daily_metrics.csv", index=False)
    selections = pd.concat([pd.read_csv(p) for p in sorted(monthly.glob("*_selection.csv"))])
    selections.to_csv(output / "selection_scores.csv", index=False)
    summary, comparisons = [], []
    for (market, model, arm, weight), group in daily.groupby(["market", "model", "arm", "risk_weight"]):
        profits = group.realised_profit_eur.to_numpy()
        summary.append(dict(market=market, model=model, arm=arm, risk_weight=weight,
            days=len(group), mean_profit_eur_day=float(profits.mean()),
            p5_profit_eur_day=float(np.quantile(profits, .05)),
            lower5_mean_profit_eur_day=-expected_shortfall_loss(-profits),
            negative_days=int((profits < 0).sum()), energy_score=float(group.energy_score.mean()),
            variogram_score=float(group.variogram_score.mean()),
            projected_profit_crps=float(group.projected_profit_crps.mean()),
            mean_throughput_mwh=float(group.throughput_mwh.mean()),
            max_physical_residual=float(group.physical_residual.max())))
    pairs = [("legacy", "residual"), ("residual", "energy_selected"),
             ("residual", "profit_selected"), ("energy_selected", "profit_selected")]
    for (market, model, weight), group in daily.groupby(["market", "model", "risk_weight"]):
        pivot = group.pivot(index="date", columns="arm", values="realised_profit_eur").sort_index()
        if not weight and np.ptp(pivot.to_numpy(), axis=1).max() > 1e-8:
            raise AssertionError("Risk-neutral dispatch differs with identical finite margins")
        for reference, candidate in pairs:
            comparisons.append(dict(market=market, model=model, risk_weight=weight,
                reference=reference, candidate=candidate, days=len(pivot),
                **paired_intervals(pivot.index, pivot[reference], pivot[candidate])))
    pd.DataFrame(summary).to_csv(output / "annual_summary.csv", index=False)
    pd.DataFrame(comparisons).to_csv(output / "paired_changes.csv", index=False)
    return dict(daily_rows=len(daily), market_model_days=int(daily.groupby(["market", "model"]).date.nunique().sum()),
                max_physical_residual=float(daily.physical_residual.max()),
                max_marginal_error=float(daily.marginal_max_error.max()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--smoke-days", type=int)
    parser.add_argument("--months", nargs="+", default=[f"2023-{m:02}" for m in range(1, 13)])
    parser.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS))
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a new output directory")
    args.output.mkdir(parents=True)
    (args.output / "monthly").mkdir()
    inputs = [PANEL, Path(__file__), Path(__file__).with_name("dependence.py"),
              ROOT / "experiments/MECH-05-dependence-selection/protocol.md",
              Path(common.__file__), ROOT / "code/dec_03/run_dec03.py", ROOT / "code/dec_01/run_dec01.py"]
    inputs += [source_path(model, market) for model in MODELS for market in ("FR", "ES")]
    inputs += list(GRAPH.glob("*/*/full/validation_predictions_raw.csv"))
    inputs += list(GRAPH.glob("*/*/full/manifest.json"))
    manifest = dict(status="running", started_unix=time.time(), experiment="MECH-05",
        smoke_days=args.smoke_days, models=args.models, months=args.months,
        scenario_count=COUNT, risk_weights=[0., .5], alpha=.95, seed=SEED,
        battery=asdict(Battery()), python=platform.python_version(),
        input_sha256={str(p.relative_to(ROOT)): sha(p) for p in inputs}, jobs=[])
    path = args.output / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    jobs = [(market, model, month, str(args.output), args.smoke_days)
            for market in ("FR", "ES") for model in args.models for month in args.months]
    try:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize) as executor:
            futures = [executor.submit(monthly_job, job) for job in jobs]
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
