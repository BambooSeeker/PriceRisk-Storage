"""Standard quantile/interval scores and paired daily-record block resampling."""
import numpy as np
import pandas as pd


def hourly_scores(frame):
    x = frame[['actual', 'q10', 'q50', 'q90']].to_numpy(float)
    if not np.isfinite(x).all():
        raise ValueError('Non-finite actual or forecast')
    y, lo, mid, hi = x.T
    if np.any(lo > mid) or np.any(mid > hi):
        raise ValueError('Quantile crossing')
    error = y[:, None] - x[:, 1:]
    tau = np.array([.1, .5, .9])
    result = pd.DataFrame({
        'mae': abs(y - mid),
        'pinball': np.maximum(tau * error, (tau - 1) * error).mean(axis=1),
        'interval_score80': hi - lo + 10 * np.maximum(lo - y, 0) + 10 * np.maximum(y - hi, 0),
        'coverage': ((y >= lo) & (y <= hi)).astype(float),
        'below_q10': (y < lo).astype(float),
        'above_q90': (y > hi).astype(float),
        'width': hi - lo,
    })
    result['date'] = pd.to_datetime(frame.date).to_numpy()
    return result


def block_indices(n, repetitions=2000, seed=20260907, length=7):
    if n <= 0:
        raise ValueError('No daily observations')
    starts = np.random.default_rng(seed).integers(0, n, size=(repetitions, int(np.ceil(n / length))))
    return ((starts[:, :, None] + np.arange(length)) % n).reshape(repetitions, -1)[:, :n]


def paired_profit(reference, candidate):
    a, b = np.asarray(reference, float), np.asarray(candidate, float)
    if a.shape != b.shape or a.ndim != 1 or not np.isfinite([a, b]).all():
        raise ValueError('Paired finite one-dimensional observations required')
    idx = block_indices(len(a))
    mean_diff = (b[idx] - a[idx]).mean(axis=1)
    p5_diff = np.quantile(b[idx], .05, axis=1) - np.quantile(a[idx], .05, axis=1)
    return dict(reference_mean=a.mean(), candidate_mean=b.mean(),
                mean_change=(b-a).mean(), mean_ci_low=np.quantile(mean_diff, .025),
                mean_ci_high=np.quantile(mean_diff, .975),
                reference_p5=np.quantile(a, .05), candidate_p5=np.quantile(b, .05),
                p5_change=np.quantile(b, .05)-np.quantile(a, .05),
                p5_ci_low=np.quantile(p5_diff, .025), p5_ci_high=np.quantile(p5_diff, .975))


def forecast_contrasts(reference, candidate):
    pd.testing.assert_frame_equal(reference[['date', 'hour', 'actual']],
                                  candidate[['date', 'hour', 'actual']])
    a, b = hourly_scores(reference), hourly_scores(candidate)
    counts = a.groupby('date').size().to_numpy()
    idx = block_indices(len(counts))
    rows = []
    for metric in ['mae', 'pinball', 'interval_score80']:
        sums = (b[metric] - a[metric]).groupby(a.date).sum().to_numpy()
        boot = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
        rows.append(dict(metric=metric, reference=a[metric].mean(),
                         candidate=b[metric].mean(), change=sums.sum()/counts.sum(),
                         ci_low=np.quantile(boot, .025), ci_high=np.quantile(boot, .975)))
    return rows
