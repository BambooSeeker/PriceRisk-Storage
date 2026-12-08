"""Chronological, monotone tree response evaluation of frozen DEC-04 schedules."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '4')
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'code/dec_04'))
from run_dec04_spqc_epqc import load_market_data, expected_delivery_timestamps

INPUT = ROOT / 'experiments/DEC-04-spqc-price-maker-bidding/results/local_day_revision_20261006'
OUT = ROOT / 'experiments/DEC-05-independent-response/results/rolling_20261006'
DATA = ROOT / 'data/processed/rep_04'
POLICIES = ['price_taker', 'linear_pqc', 'nonlinear_epqc']
POWERS = [120, 1000, 1500, 2000, 4000]
TZ = {'FR': 'Europe/Paris', 'ES': 'Europe/Madrid'}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def indexed(name):
    d = pd.read_parquet(DATA / name)
    if 'timestamp_utc' in d:
        d = d.set_index(pd.to_datetime(d.pop('timestamp_utc'), utc=True))
    d.index = pd.to_datetime(d.index, utc=True)
    return d


def features(market):
    panel, predictions = load_market_data(market)
    panel = panel.set_index('timestamp_utc').sort_index()
    panel.index = pd.to_datetime(panel.index, utc=True)
    local = panel.index.tz_convert(TZ[market])
    x = pd.DataFrame({'residual_demand_mw': panel.net_load_actual_mw}, index=panel.index)
    x['hour_sin'] = np.sin(2*np.pi*local.hour/24)
    x['hour_cos'] = np.cos(2*np.pi*local.hour/24)
    x['season_sin'] = np.sin(2*np.pi*local.dayofyear/365.25)
    x['season_cos'] = np.cos(2*np.pi*local.dayofyear/365.25)
    x['working_day'] = (local.dayofweek < 5).astype(int)
    x['carbon_price'] = indexed('world_bank_carbon_price.parquet')[f'carbon_price_{market}'].reindex(x.index)
    x['hydro_storage'] = indexed('entsoe_hydro_storage_hourly.parquet')[f'filling_rate_{market}'].reindex(x.index)
    if market == 'FR':
        x['nuclear_availability'] = indexed('rte_nuclear_availability_fr.parquet').nuclear_avail.reindex(x.index)
    else:
        x['gas_price'] = indexed('mibgas_features.parquet').gas_price_ES.reindex(x.index)
    actual = predictions.set_index('timestamp_utc').actual
    actual.index = pd.to_datetime(actual.index, utc=True)
    assert actual.index.is_unique
    return panel, x, actual


def fit_model(x, y, leaves):
    model = HistGradientBoostingRegressor(
        max_iter=160, learning_rate=.05, max_leaf_nodes=leaves,
        min_samples_leaf=40, l2_regularization=1., early_stopping=False,
        monotonic_cst=[1]+[0]*(x.shape[1]-1), random_state=20261006)
    return model.fit(x, y)


def prices(model, x, observed, net):
    shifted = x.copy()
    shifted.iloc[:, 0] -= np.asarray(net)
    delta = model.predict(shifted) - model.predict(x)
    return np.asarray(observed) + delta, delta


def intervals(a, b):
    rng = np.random.default_rng(20260918)
    n = len(a)
    starts = rng.integers(n, size=(5000, (n+6)//7))
    idx = ((starts[:, :, None]+np.arange(7)) % n).reshape(5000, -1)[:, :n]
    differences = (a[idx]-b[idx]).mean(axis=1)
    return np.quantile(differences, [.025, .975])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/'models').mkdir(exist_ok=True)
    daily, hourly, fit_rows, candidate_rows, hashes = [], [], [], [], []
    max_price_mismatch = max_load_mismatch = max_physical = max_monotonic_violation = 0.
    for market in TZ:
        panel, x, actual = features(market)
        schedules = {}
        for power in POWERS:
            path = INPUT / f'power_{power}mw/{market}_hourly_bids.csv'
            hashes.append({'path':str(path), 'sha256':sha(path)})
            d = pd.read_csv(path)
            schedules[power] = d[d.policy.isin(POLICIES)].copy()
        for month in range(1, 13):
            origin = pd.Timestamp(2023, month, 1).tz_localize(TZ[market])
            cutoff = origin-pd.DateOffset(days=28)
            begin = origin-pd.DateOffset(days=180)
            history = (x.index >= begin.tz_convert('UTC')) & (x.index < origin.tz_convert('UTC'))
            valid = history & x.residual_demand_mw.notna() & panel.price_da_eur_mwh.notna()
            train = valid & (x.index < cutoff.tz_convert('UTC'))
            val = valid & (x.index >= cutoff.tz_convert('UTC'))
            candidates = []
            for leaves in [7, 15, 31]:
                model = fit_model(x.loc[train], panel.loc[train, 'price_da_eur_mwh'], leaves)
                mae = float(np.mean(np.abs(model.predict(x.loc[val])-panel.loc[val, 'price_da_eur_mwh'])))
                candidates.append((mae, leaves))
                candidate_rows.append(dict(market=market, month=month, leaves=leaves, validation_mae=mae))
            mae, leaves = min(candidates)
            model = fit_model(x.loc[valid], panel.loc[valid, 'price_da_eur_mwh'], leaves)
            model_path = OUT/f'models/{market}_2023-{month:02}.joblib'
            joblib.dump(model, model_path)
            hashes.append({'path':str(model_path), 'sha256':sha(model_path)})
            test_idx = x.index[(x.index.tz_convert(TZ[market]).year == 2023) & (x.index.tz_convert(TZ[market]).month == month)]
            test_valid = x.loc[test_idx].residual_demand_mw.notna() & panel.loc[test_idx].price_da_eur_mwh.notna()
            test_idx = test_idx[test_valid]
            model_mae = float(np.mean(np.abs(model.predict(x.loc[test_idx])-panel.loc[test_idx, 'price_da_eur_mwh'])))
            lo, hi = x.loc[valid, 'residual_demand_mw'].min(), x.loc[valid, 'residual_demand_mw'].max()
            fit_rows.append(dict(market=market,month=month,leaves=leaves,train_rows=int(train.sum()),
                                 validation_rows=int(val.sum()),refit_rows=int(valid.sum()),validation_mae=mae,
                                 test_mae=model_mae,history_end=str(x.index[valid].max()),
                                 demand_min=lo,demand_max=hi,
                                 missing_context_fraction=float(x.loc[valid].iloc[:, 1:].isna().to_numpy().mean())))
            for power, all_bids in schedules.items():
                bids = all_bids[pd.to_datetime(all_bids.delivery_date).dt.month.eq(month)]
                for (day, policy), group in bids.groupby(['delivery_date', 'policy'], sort=True):
                    group = group.sort_values('period')
                    idx = expected_delivery_timestamps(pd.Timestamp(day), market)
                    assert len(idx) == len(group) and np.array_equal(group.period, np.arange(len(idx)))
                    assert x.index.is_unique and idx.isin(x.index).all()
                    xx = x.loc[idx]
                    yy = actual.loc[idx].to_numpy()
                    raw = panel.loc[idx, 'price_da_eur_mwh'].to_numpy()
                    assert np.isfinite(yy).all()
                    assert np.allclose(raw[np.isfinite(raw)], yy[np.isfinite(raw)], atol=1e-6)
                    load = xx.residual_demand_mw.to_numpy()
                    price_error = float(np.max(np.abs(yy-group.observed_price_eur_mwh.to_numpy())))
                    load_error = float(np.max(np.abs(load-group.load_actual_mw.to_numpy())))
                    max_price_mismatch = max(max_price_mismatch, price_error)
                    max_load_mismatch = max(max_load_mismatch, load_error)
                    assert price_error < 1e-6 and load_error < 1e-5, (market, power, day, policy, price_error, load_error)
                    net = group.net_offer_mw.to_numpy()
                    pp, delta = prices(model, xx, yy, net)
                    max_monotonic_violation = max(max_monotonic_violation, float(np.max(delta*net)))
                    assert (delta*net <= 1e-6).all()
                    charge, discharge, soc = [group[c].to_numpy() for c in ['charge_mw', 'discharge_mw', 'soc_mwh']]
                    residual = max(np.max(np.abs(soc-np.r_[0.,soc[:-1]]-.95*charge+discharge/.95)),
                                   abs(soc[-1]), max(0., (charge+discharge-power).max()),
                                   max(0., -soc.min()), max(0., soc.max()-power),
                                   np.max(np.abs(net-discharge+charge)))
                    max_physical = max(max_physical, float(residual))
                    assert residual < 1e-3
                    throughput = float((charge+discharge).sum())
                    daily.append(dict(market=market,power_mw=power,delivery_date=day,policy=policy,
                                      periods=len(idx),profit_eur=float(pp@net-5*throughput),throughput_mwh=throughput,
                                      mean_absolute_response=float(np.abs(delta).mean())))
                    for i,t in enumerate(idx):
                        hourly.append(dict(market=market,power_mw=power,delivery_date=day,policy=policy,
                                           timestamp_utc=str(t),period=i,net_offer_mw=net[i],observed_price=yy[i],
                                           independent_price=pp[i],response=delta[i],
                                           baseline_outside=not lo<=load[i]<=hi,
                                           shifted_outside=not lo<=load[i]-net[i]<=hi))
            print(f'{market} month {month:02}: selected leaves={leaves}, past-validation MAE={mae:.3f}', flush=True)
    daily = pd.DataFrame(daily)
    hourly = pd.DataFrame(hourly)
    daily.to_csv(OUT/'daily_metrics.csv',index=False)
    hourly.to_csv(OUT/'hourly_response.csv',index=False)
    pd.DataFrame(fit_rows).to_csv(OUT/'monthly_fit.csv',index=False)
    pd.DataFrame(candidate_rows).to_csv(OUT/'validation_candidates.csv',index=False)
    summaries, comparisons = [], []
    for (market,power), group in daily.groupby(['market','power_mw']):
        wide = group.pivot(index='delivery_date',columns='policy',values='profit_eur').sort_index()
        assert wide.notna().all().all()
        for policy in POLICIES:
            y = wide[policy]
            h = hourly[(hourly.market==market)&(hourly.power_mw==power)&(hourly.policy==policy)]
            summaries.append(dict(market=market,power_mw=power,policy=policy,days=len(y),mean_profit=y.mean(),
                                  p5_profit=y.quantile(.05),negative_days=int((y<0).sum()),
                                  baseline_outside_share=h.baseline_outside.mean(),shifted_outside_share=h.shifted_outside.mean()))
            if policy != 'price_taker':
                diff = y-wide.price_taker
                low, high = intervals(y.to_numpy(),wide.price_taker.to_numpy())
                comparisons.append(dict(market=market,power_mw=power,policy=policy,
                                        profit_gain_eur_day=diff.mean(),profit_gain_pct=100*diff.mean()/wide.price_taker.mean(),
                                        gain_ci_low=low,gain_ci_high=high,positive_gain_days_share=(diff>0).mean()))
    pd.DataFrame(summaries).to_csv(OUT/'annual_summary.csv',index=False)
    pd.DataFrame(comparisons).to_csv(OUT/'paired_policy_changes.csv',index=False)
    for path in [ROOT/'data/processed/entsoe_market_hourly_panel.parquet',
                 DATA/'world_bank_carbon_price.parquet',DATA/'entsoe_hydro_storage_hourly.parquet',
                 DATA/'rte_nuclear_availability_fr.parquet',DATA/'mibgas_features.parquet',
                 Path(__file__),ROOT/'experiments/DEC-05-independent-response/protocol.md']:
        hashes.append({'path':str(path),'sha256':sha(path)})
    from run_dec04_spqc_epqc import PREDICTIONS
    for market in TZ:
        path = PREDICTIONS/f'{market}_predictions_calibrated.csv'
        hashes.append({'path':str(path),'sha256':sha(path)})
    manifest = dict(status='completed',sklearn=sklearn.__version__,models=len(fit_rows),daily_rows=len(daily),
                    hourly_rows=len(hourly),max_price_mismatch=max_price_mismatch,max_load_mismatch=max_load_mismatch,
                    max_physical_residual=max_physical,max_monotonic_sign_product=max_monotonic_violation,files=hashes)
    (OUT/'verification.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(pd.DataFrame(comparisons).to_string(index=False),flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        main()
