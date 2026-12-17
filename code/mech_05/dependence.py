"""Marginal-preserving dependence candidates and proper distribution scores."""
from __future__ import annotations

import numpy as np
from scipy.spatial.distance import pdist
from scipy.stats import norm, rankdata

Z90 = float(norm.ppf(.9))


def marginal_samples(quantiles, count=365):
    q = np.asarray(quantiles, float)
    if q.ndim != 2 or q.shape[1] != 3 or not np.isfinite(q).all():
        raise ValueError("Expected finite horizon by three quantiles")
    if np.any(np.diff(q, axis=1) < 0):
        raise ValueError("Crossed quantiles")
    z = norm.ppf((np.arange(count) + .5) / count)[:, None]
    lower = np.maximum((q[:, 1] - q[:, 0]) / Z90, 1e-6)
    upper = np.maximum((q[:, 2] - q[:, 1]) / Z90, 1e-6)
    return q[None, :, 1] + np.where(z < 0, lower, upper) * z


def rearrange(margins, correlation, normals):
    margins, corr, normals = [np.asarray(v, float) for v in (margins, correlation, normals)]
    if normals.shape != margins.shape or corr.shape != (margins.shape[1],) * 2:
        raise ValueError("Scenario dimensions disagree")
    scores = normals @ np.linalg.cholesky(corr).T
    ranks = np.argsort(np.argsort(scores, axis=0, kind="stable"), axis=0, kind="stable")
    return np.take_along_axis(margins, ranks, axis=0)


def residual_correlation(errors):
    errors = np.asarray(errors, float)
    if errors.ndim != 2 or errors.shape[0] < 10 or not np.isfinite(errors).all():
        raise ValueError("At least ten complete residual days required")
    ranks = np.column_stack([rankdata(v, method="average") for v in errors.T])
    gaussian = norm.ppf((ranks - .5) / len(errors))
    from sklearn.covariance import LedoitWolf
    covariance = LedoitWolf().fit(gaussian).covariance_
    scale = np.sqrt(np.maximum(np.diag(covariance), 1e-12))
    corr = covariance / np.outer(scale, scale)
    corr = .999 * corr + .001 * np.eye(errors.shape[1])
    np.fill_diagonal(corr, 1.)
    return corr


def delivery_correlation(clock_correlation, clock_hours):
    hours = np.asarray(clock_hours, int)
    corr = np.asarray(clock_correlation)[np.ix_(hours, hours)]
    # A tiny period-specific component keeps repeated autumn hours nonsingular.
    return .999 * corr + .001 * np.eye(len(hours))


def energy_score(samples, observed):
    samples, observed = np.asarray(samples, float), np.asarray(observed, float)
    count, horizon = samples.shape
    first = np.linalg.norm(samples - observed, axis=1).mean()
    second = pdist(samples).sum() / count**2
    return float((first - second) / np.sqrt(horizon))


def variogram_score(samples, observed):
    samples, observed = np.asarray(samples, float), np.asarray(observed, float)
    i, j = np.triu_indices(len(observed), 1)
    weights = 1. / (j - i)
    forecast = np.sqrt(np.abs(samples[:, i] - samples[:, j])).mean(axis=0)
    realised = np.sqrt(np.abs(observed[i] - observed[j]))
    return float(np.dot(weights, (realised - forecast)**2) / weights.sum())


def crps(samples, observed):
    values = np.sort(np.asarray(samples, float))
    count = len(values)
    correction = np.dot(2 * np.arange(count) - count + 1, values) / count**2
    return float(np.abs(values - observed).mean() - correction)


def expected_shortfall_loss(losses, alpha=.95):
    values = np.sort(np.asarray(losses, float))[::-1]
    mass = len(values) * (1 - alpha)
    whole = int(np.floor(mass))
    remainder = mass - whole
    total = values[:whole].sum()
    if remainder > 1e-12:
        total += remainder * values[whole]
    return float(total / mass)


def calendar_bootstrap_indices(dates, resamples=2000, seed=20261023):
    import pandas as pd
    dates = pd.DatetimeIndex(dates)
    if not dates.is_unique or not dates.is_monotonic_increasing:
        raise ValueError("Dates must be sorted and unique")
    calendar = pd.date_range(dates.min(), dates.max(), freq="D")
    positions = calendar.get_indexer(dates)
    rng = np.random.default_rng(seed)
    starts = rng.integers(len(calendar), size=(resamples, (len(calendar) + 6) // 7))
    indices = ((starts[:, :, None] + np.arange(7)) % len(calendar)).reshape(resamples, -1)
    indices = indices[:, :len(calendar)]
    return positions, indices


def paired_intervals(dates, reference, candidate):
    import pandas as pd
    reference, candidate = np.asarray(reference, float), np.asarray(candidate, float)
    positions, indices = calendar_bootstrap_indices(dates)
    length = (pd.Timestamp(max(dates)) - pd.Timestamp(min(dates))).days + 1
    a, b = np.full(length, np.nan), np.full(length, np.nan)
    a[positions], b[positions] = reference, candidate
    aa, bb = a[indices], b[indices]
    means = np.nanmean(bb - aa, axis=1)
    p5 = np.nanquantile(bb, .05, axis=1) - np.nanquantile(aa, .05, axis=1)
    return dict(mean_change=float((candidate - reference).mean()),
                mean_ci_low=float(np.quantile(means, .025)),
                mean_ci_high=float(np.quantile(means, .975)),
                p5_change=float(np.quantile(candidate, .05) - np.quantile(reference, .05)),
                p5_ci_low=float(np.quantile(p5, .025)), p5_ci_high=float(np.quantile(p5, .975)))
