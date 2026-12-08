"""Recompute attribution shares and archived response-support profit contributions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"code/model_01"))
from market_day_samples import delivery_timestamps, MARKET_TIMEZONES
from dependence import paired_intervals

DEC04 = ROOT/"experiments/DEC-04-spqc-price-maker-bidding/results/local_day_revision_20261006"
DEC05 = ROOT/"experiments/DEC-05-independent-response/results/rolling_20261006"


def attribution(output):
    path = ROOT/"experiments/MECH-03-graph-shap-attribution/results/predictive_shap_20260918/kernelshap_feature_groups.csv"
    frame = pd.read_csv(path)
    keys = ["market", "month", "delivery_date", "state"]
    if not frame.groupby(keys).size().eq(8).all():
        raise AssertionError("Incomplete feature group attribution")
    frame["absolute_shap"] = frame.shap_eur_mwh.abs()
    frame["share"] = frame.absolute_shap / frame.groupby(keys).absolute_shap.transform("sum")
    sums = frame.groupby(keys).agg(shap=("shap_eur_mwh", "sum"), baseline=("baseline_eur_mwh", "first"), prediction=("prediction_eur_mwh", "first"), share=("share", "sum"))
    np.testing.assert_allclose(sums.shap+sums.baseline, sums.prediction, atol=1e-8)
    np.testing.assert_allclose(sums.share, 1., atol=1e-12)
    frame.to_csv(output/"normalised_attribution_samples.csv", index=False)
    rows = []
    for (market, feature), group in frame.groupby(["market", "feature_group"]):
        pivot = group.pivot(index="month", columns="state", values="share").sort_index()
        rng = np.random.default_rng(20261023)
        indices = rng.integers(len(pivot), size=(2000, len(pivot)))
        differences = 100*(pivot["tail"]-pivot.typical).to_numpy()
        boot = differences[indices].mean(axis=1)
        rows.append(dict(market=market, feature_group=feature,
            typical_share_pct=100*float(pivot.typical.mean()),
            selected_extreme_share_pct=100*float(pivot["tail"].mean()),
            mean_difference_pp=float(differences.mean()),
            selected_month_pair_ci_low=float(np.quantile(boot, .025)),
            selected_month_pair_ci_high=float(np.quantile(boot, .975)),
            positive_month_pairs=int((differences > 0).sum()), pairs=len(pivot),
            explanation_target="daily_mean_q50",
            inference_unit="selected_paired_market_month_states"))
    pd.DataFrame(rows).to_csv(output/"normalised_attribution_summary.csv", index=False)
    return dict(samples=len(sums), max_additivity_error=float(np.abs(sums.shap+sums.baseline-sums.prediction).max()),
                target="daily mean q50; states selected by an extreme realised hourly price",
                scope="Selected typical/extreme states; not attribution of q90 or operating profit P5")


def support_partition(output):
    tree_hourly = pd.read_csv(DEC05/"hourly_response.csv")
    tree_daily = pd.read_csv(DEC05/"daily_metrics.csv")
    policy_rows, pair_rows, levels = [], [], []
    max_error = 0.
    for market in ("FR", "ES"):
        for power in (120, 1000, 1500, 2000, 4000):
            folder = DEC04/f"power_{power}mw"
            bids = pd.read_csv(folder/f"{market}_hourly_bids.csv")
            bids = bids[bids.policy.isin(["price_taker", "linear_pqc", "nonlinear_epqc"])].copy()
            curves = pd.read_csv(folder/f"{market}_epqc_curves.csv")
            bounds = curves.groupby(["origin", "working_day", "delivery_hour"]).residual_demand_mw.agg(lower="min", upper="max").reset_index()
            clock = {day: delivery_timestamps(day, market).tz_convert(MARKET_TIMEZONES[market]).hour.to_numpy()
                     for day in bids.delivery_date.unique()}
            bids["delivery_hour"] = [clock[d][int(h)] for d, h in zip(bids.delivery_date, bids.period)]
            dates = pd.to_datetime(bids.delivery_date)
            bids["origin"], bids["working_day"] = dates.dt.strftime("%Y-%m-01"), (dates.dt.dayofweek < 5).astype(int)
            bids = bids.merge(bounds, on=["origin", "working_day", "delivery_hour"], validate="many_to_one")
            bids["baseline_outside"] = ~bids.load_actual_mw.between(bids.lower, bids.upper)
            bids["shifted_outside"] = ~(bids.load_actual_mw-bids.net_offer_mw).between(bids.lower, bids.upper)
            bids["hourly_profit"] = bids.settlement_price_eur_mwh*bids.net_offer_mw-5*(bids.charge_mw+bids.discharge_mw)
            primary_daily = pd.read_csv(folder/f"{market}_daily_metrics.csv")
            primary_daily = primary_daily[primary_daily.policy.isin(bids.policy.unique())]
            calc = bids.groupby(["delivery_date", "policy"]).hourly_profit.sum()
            expected = primary_daily.set_index(["delivery_date", "policy"]).profit_eur
            max_error = max(max_error, float(np.abs(calc-expected).max()))
            bases = {"primary": bids}
            selected_tree = tree_hourly[tree_hourly.market.eq(market)&tree_hourly.power_mw.eq(power)].copy()
            selected_tree = selected_tree.merge(bids[["delivery_date", "policy", "period", "charge_mw", "discharge_mw"]],
                on=["delivery_date", "policy", "period"], validate="one_to_one")
            selected_tree["hourly_profit"] = selected_tree.independent_price*selected_tree.net_offer_mw-5*(selected_tree.charge_mw+selected_tree.discharge_mw)
            bases["independent_gbt"] = selected_tree
            for response, group in bases.items():
                for policy, p in group.groupby("policy"):
                    daily = p.groupby("delivery_date").hourly_profit.sum().sort_index()
                    levels.append(dict(market=market, power_mw=power, response=response, policy=policy,
                        days=len(daily), mean_profit_eur_day=float(daily.mean()), p5_profit_eur_day=float(daily.quantile(.05))))
                for policy in ("linear_pqc", "nonlinear_epqc"):
                    selected = group[group.policy.eq(policy)].copy()
                    taker = group[group.policy.eq("price_taker")].copy()
                    pair = selected.merge(taker, on=["delivery_date", "period"], suffixes=("_feedback", "_taker"), validate="one_to_one")
                    outside = pair.baseline_outside_feedback | pair.baseline_outside_taker
                    crossing = pair.shifted_outside_feedback | pair.shifted_outside_taker
                    pair["category"] = np.select([outside, crossing], ["baseline_outside", "injection_crosses_support"], default="both_policies_within_support")
                    pair["gain"] = pair.hourly_profit_feedback-pair.hourly_profit_taker
                    total_gain = float(pair.gain.sum())
                    days = pair.delivery_date.nunique()
                    for category, p in pair.groupby("category"):
                        policy_rows.append(dict(market=market, power_mw=power, response=response, policy=policy,
                            support_category=category, hours=len(p), days=days,
                            total_gain_eur=float(p.gain.sum()), mean_contribution_eur_day=float(p.gain.sum()/days),
                            share_of_total_gain=float(p.gain.sum()/total_gain) if abs(total_gain) > 1e-8 else np.nan))
                    pair_rows.append(dict(market=market, power_mw=power, response=response, policy=policy,
                        days=days, total_gain_eur=total_gain,
                        partition_sum_eur=float(pair.groupby("category").gain.sum().sum())))
            td = selected_tree.groupby(["delivery_date", "policy"]).hourly_profit.sum()
            te = tree_daily[tree_daily.market.eq(market)&tree_daily.power_mw.eq(power)].set_index(["delivery_date", "policy"]).profit_eur
            max_error = max(max_error, float(np.abs(td-te).max()))
    if max_error > 1e-5:
        raise AssertionError(f"Archived settlement reconciliation: {max_error}")
    pd.DataFrame(levels).to_csv(output/"fixed_policy_absolute_levels.csv", index=False)
    pd.DataFrame(policy_rows).to_csv(output/"support_profit_contributions.csv", index=False)
    pd.DataFrame(pair_rows).to_csv(output/"support_partition_reconciliation.csv", index=False)
    return dict(policy_levels=len(levels), policy_contrasts=len(pair_rows), max_daily_reconciliation_error_eur=max_error)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    record = dict(status="running")
    try:
        record["attribution"] = attribution(args.output)
        record["response_support"] = support_partition(args.output)
        record["status"] = "completed"
    except Exception as exc:
        record["status"], record["error"] = "failed", repr(exc)
        raise
    finally:
        (args.output/"audit.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
