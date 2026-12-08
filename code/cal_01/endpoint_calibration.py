"""Expansion-only endpoint calibration fitted solely to validation residuals.

Uses the order-statistic construction in Romano et al. (2019), CQR.
Separate one-sided corrections allocate 0.10 miscoverage to each endpoint.
Rolling dependent observations and model-selection reuse are assessed empirically;
no exchangeability-based coverage guarantee is asserted for this application.
"""
import numpy as np


def order_statistic(scores, coverage):
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1 or not len(scores) or not np.isfinite(scores).all():
        raise ValueError('Expected nonempty finite one-dimensional scores')
    if not 0 < coverage < 1:
        raise ValueError('Coverage must lie in (0, 1)')
    rank = int(np.ceil((len(scores) + 1) * coverage))
    if rank > len(scores):
        raise ValueError('Insufficient observations for a finite correction')
    return float(np.partition(scores, rank - 1)[rank - 1])


def fit_corrections(actual, lower, upper):
    y, lo, hi = [np.asarray(v, dtype=float) for v in (actual, lower, upper)]
    if y.shape != lo.shape or y.shape != hi.shape or np.any(lo > hi):
        raise ValueError('Mismatched arrays or crossed endpoints')
    left, right = np.maximum(lo-y, 0), np.maximum(y-hi, 0)
    shared = order_statistic(np.maximum(left, right), .8)
    return {
        'symmetric': (shared, shared),
        'directional': (order_statistic(left, .9), order_statistic(right, .9)),
    }


def apply_corrections(lower, median, upper, corrections):
    lo, mid, hi = [np.asarray(v, dtype=float) for v in (lower, median, upper)]
    if lo.shape != mid.shape or lo.shape != hi.shape:
        raise ValueError('Mismatched quantile shapes')
    if not all(np.isfinite(v).all() for v in (lo, mid, hi)):
        raise ValueError('Nonfinite quantiles')
    if np.any(lo > mid) or np.any(mid > hi):
        raise ValueError('Crossed raw quantiles')
    a, b = corrections
    if not np.isfinite([a,b]).all() or min(a,b)<0:
        raise ValueError('Corrections must be finite nonnegative expansions')
    return lo-a, mid.copy(), hi+b
