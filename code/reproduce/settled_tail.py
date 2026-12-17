"""Paired daily profit and lower-tail mean changes for the 2 GW portfolio.

All policies are evaluated on the same dates within a market. We independently
sort each policy's daily profit in each paired resample, including a fraction
of the boundary day when the required probability mass is not integral.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT = ROOT / 'experiments/DEC-06-joint-risk-feedback/results/annual_numerical_revision_20261023'
MARKETS = {'FR': 349, 'ES': 365}
POLICIES = {'linear_pqc': 'Linear PQC', 'nonlinear_epqc': 'Nonlinear EPQC'}
DEPENDENCE = {'legacy': 'Historical', 'profit_selected': 'Profit CRPS selection'}
SETTLEMENT = {'primary': 'EPQC', 'independent_gbt': 'GBT'}
N_BOOT = 2000
SEED = 20261023


def tail_mean(a, probability=0.05):
    """Return the mean in the lower probability mass along the last axis."""
    if not 0 < probability < 1:
        raise ValueError('Tail probability must lie strictly between 0 and 1')
    a = np.asarray(a, dtype=float)
    if np.isinf(a).any():
        raise ValueError('Non-finite profit')
    w = np.sort(np.atleast_2d(a), axis=-1)
    if w.ndim != 2:
        raise ValueError('Expected a vector or a matrix of daily profits')
    mass = np.sum(~np.isnan(w), axis=1) * probability
    if np.any(mass <= 0):
        raise ValueError('Empty comparison period')
    whole = np.floor(mass).astype(int)
    i = np.arange(len(whole))
    s = np.cumsum(np.column_stack([np.zeros(len(w)), w]), axis=1)
    result = (s[i, whole] + (mass - whole) * w[i, whole]) / mass
    return result if a.ndim == 2 else float(result[0])


def calendar_blocks(dates):
    """Match the calendar blocks in code/mech_05/dependence.py, retaining gaps."""
    dates = pd.DatetimeIndex(dates)
    if not (dates.is_unique and dates.is_monotonic_increasing):
        raise ValueError('Dates must be unique and ordered')
    days = pd.date_range(dates.min(), dates.max(), freq='D')
    starts = np.random.default_rng(SEED).integers(len(days), size=(N_BOOT, (len(days) + 6) // 7))
    ix = ((starts[:, :, None] + np.arange(7)) % len(days)).reshape(N_BOOT, -1)
    return days.get_indexer(dates), ix[:, :len(days)]


def policy_changes(pair):
    for w in [0., .5]:
        if pair[w].isna().any():
            raise ValueError('No missing values allowed on matched dates')
    pos, ix = calendar_blocks(pair.index)
    pad = np.full((int(pos.max()) + 1, 2), np.nan)
    profits = pair[[0., .5]].to_numpy()
    pad[pos] = profits
    a, b = pad[ix, 0], pad[ix, 1]
    means = np.nanmean(b - a, axis=1)
    tails = tail_mean(b) - tail_mean(a)
    q5 = pair[[0., .5]].quantile(.05).to_numpy()
    t0, t1 = tail_mean(profits.T)
    return dict(mean0=profits[:, 0].mean(), mean1=profits[:, 1].mean(),
                mean_change=(profits[:, 1]-profits[:, 0]).mean(), p5_change=q5[1]-q5[0],
                tail0=t0, tail1=t1, tail_change=t1-t0), means, tails


def recompute(out=None):
    """Check all market × dependence × settlement × policy pairs. Units are EUR/day."""
    daily = pd.read_csv(EXPERIMENT/'daily_metrics.csv')
    assert len(daily) == 17136 and daily.power_mw.eq(2000).all()
    keys = ['market','arm','settlement','policy']
    summary = pd.read_csv(EXPERIMENT/'annual_summary.csv').set_index(keys+['risk_weight']).sort_index()
    contrasts = pd.read_csv(EXPERIMENT/'paired_changes.csv')
    ci = contrasts[contrasts.contrast.isin(['risk_effect','mean_risk_feedback_interaction'])].set_index(keys+['contrast']).sort_index()
    assert ci.index.is_unique and summary.index.is_unique
    rows, pairs = [], {}
    for key, g in daily.groupby(keys, sort=True):
        data = g.pivot(index='date', columns='risk_weight', values='realised_profit_eur').sort_index()
        assert len(data) == MARKETS[key[0]] and set(data) == {0.,.5}
        changes, means, tails = policy_changes(data)
        r = ci.loc[key+('risk_effect',)]
        for w, c in [(0.,'0'),(.5,'1')]:
            a = summary.loc[key+(w,)]
            np.testing.assert_allclose([changes['tail'+c],changes['mean'+c]],
                                       [a.lower5_profit_eur_day,a.mean_profit_eur_day],rtol=0,atol=1e-6)
        lo,hi = np.quantile(means,[.025,.975])
        np.testing.assert_allclose([changes['mean_change'],changes['p5_change'],lo,hi],
                                   [r.mean_change,r.p5_change,r.mean_ci_low,r.mean_ci_high],rtol=0,atol=1e-6)
        pairs[key] = data.index, changes, means, tails
    for m in MARKETS:
        for arm in DEPENDENCE:
            for settlement in SETTLEMENT:
                k = (m,arm,settlement)
                days, ref, base_means, base_tails = pairs[k+('price_taker',)]
                for policy in POLICIES:
                    key = k+(policy,)
                    dates,c,means,tails = pairs[key]
                    assert dates.equals(days)
                    interaction = c['mean_change'] - ref['mean_change']
                    low,high = np.quantile(means-base_means,[.025,.975])
                    r = ci.loc[key+('mean_risk_feedback_interaction',)]
                    np.testing.assert_allclose([interaction,low,high],
                                               [r.mean_change,r.mean_ci_low,r.mean_ci_high],rtol=0,atol=1e-6)
                    ql,qh = np.quantile(tails,[.025,.975])
                    ml,mh = np.quantile(means,[.025,.975])
                    rows.append(dict(zip(keys,key),days=len(days),**c,
                                     mean_ci_low=ml,mean_ci_high=mh,taker_change=ref['mean_change'],
                                     interaction=interaction,interaction_low=low,interaction_high=high,
                                     tail_low=ql,tail_high=qh,taker_tail_change=ref['tail_change']))
    x = pd.DataFrame(rows)
    assert len(x)==16 and (x.interaction_high<0).all()
    assert (x.mean_change<0).sum()==7 and (x.mean_change>0).sum()==9
    assert (x.taker_change>0).all() and (x.tail_change>0).all() and (x.tail_low>0).sum()==12
    assert (x.tail_change<x.taker_tail_change).all()
    assert (x.mean_ci_high<0).sum()==3
    assert (x.loc[x.mean_change<0,'tail_low']>0).sum()==3
    assert not ((x.mean_ci_high<0)&(x.tail_low>0)).any()
    if out is not None:
        out=Path(out)
        out.mkdir(parents=True,exist_ok=True)
        x.to_csv(out/'settled_tail_changes_eur_day.csv',index=False,float_format='%.10f')
    return x


if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'reproduced')
    a=parser.parse_args()
    v=recompute(a.output)
    print('Paired comparisons:',len(v))
    print('Lower-tail mean gain, kEUR/day:', *(round(t/1000,2) for t in [v.tail_change.min(),v.tail_change.max()]))
    print('Pointwise intervals above zero:',int((v.tail_low>0).sum()))
