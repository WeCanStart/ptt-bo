"""Split-conformal intervals and diagnostics for completion on a finite pool."""

import numpy as np
from scipy.stats import rankdata

from pttbo.tensor_completion import squared_separation


def conformal_radius(residual, scale, alpha):
    """Finite-sample split-conformal quantile, including the infinity case."""
    n = len(residual)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    if k > n:
        return np.inf
    return float(np.partition(residual / scale, k - 1)[k - 1])


def weighted_conformal_radii(scores, calibration_weights, test_weights, alpha):
    """Split-conformal weighted quantiles with a test-specific mass at infinity."""
    scores = np.asarray(scores, dtype=float)
    calibration_weights = np.asarray(calibration_weights, dtype=float)
    test_weights = np.asarray(test_weights, dtype=float)
    if (scores.ndim != 1 or calibration_weights.shape != scores.shape or test_weights.ndim != 1
            or not 0 < alpha < 1 or not np.isfinite(scores).all() or (scores < 0).any()
            or not np.isfinite(calibration_weights).all() or (calibration_weights <= 0).any()
            or not np.isfinite(test_weights).all() or (test_weights <= 0).any()):
        raise ValueError('Expected finite scores, positive finite aligned weights and 0 < alpha < 1')
    order = np.argsort(scores)
    cumulative = np.cumsum(calibration_weights[order])
    total = cumulative[-1] if len(cumulative) else 0.
    cutoffs = np.nextafter((1 - alpha) * (total + test_weights), -np.inf)
    return np.r_[scores[order], np.inf][np.searchsorted(cumulative, cutoffs)]


def rank_correlation(a, b):
    a, b = rankdata(a), rankdata(b)
    a, b = a - a.mean(), b - b.mean()
    normalizer = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / normalizer) if normalizer > 0 else None


def nearest_scale(x, observed, shape, ordered):
    parts = [squared_separation(x[i:i + 256], observed, shape, ordered)
             for i in range(0, len(x), 256)]
    return np.sqrt(np.concatenate(parts))


def _interval_stats(error, radius, alpha):
    return dict(coverage=float((error <= radius).mean()),
                width=float(2 * radius.mean()),
                interval_score=float(np.mean(2 * radius + (2 / alpha) * np.maximum(error - radius, 0.))))


GAUSSIAN_LEVELS = ((0.1, 1.6448536269514722), (0.05, 1.959963984540054))


def gaussian_intervals(error, sd):
    return {str(round(1 - alpha, 2)): _interval_stats(error, z * sd, alpha)
            for alpha, z in GAUSSIAN_LEVELS}


def calibration_metrics(cal_error, cal_sd, cal_distance, test_error, test_sd, test_distance,
                        ref_sd, ref_distance):
    """Fit quantiles while keeping the score scales fixed before calibration."""
    unit = np.ones_like
    ref_sd, ref_distance = max(ref_sd, 1e-6), max(ref_distance, 1e-6)
    sd_floor, distance_floor = 0.1 * ref_sd, 0.1 * ref_distance
    calib_spread = np.maximum(cal_sd, sd_floor)
    test_spread = np.maximum(test_sd, sd_floor)
    calib_distance = np.maximum(cal_distance, distance_floor)
    test_distance_floor = np.maximum(test_distance, distance_floor)
    candidates = {
        'constant': (unit(cal_error), unit(test_error)),
        'tt_sd': (calib_spread, test_spread),
        'distance': (calib_distance, test_distance_floor),
        'combined': (np.hypot(calib_spread / ref_sd, calib_distance / ref_distance),
                     np.hypot(test_spread / ref_sd, test_distance_floor / ref_distance)),
    }
    results = {}
    for level, gaussian in gaussian_intervals(test_error, test_sd).items():
        alpha = round(1 - float(level), 2)
        intervals = {'gaussian': gaussian}
        for name, (fit_scale, predict_scale) in candidates.items():
            radius = conformal_radius(cal_error, fit_scale, alpha)
            intervals[name] = (_interval_stats(test_error, radius * predict_scale, alpha)
                               if np.isfinite(radius) else None)
        results[level] = intervals

    # Distance bins ask whether the variance ranks error among points with comparable coverage.
    cutpoints = np.quantile(cal_distance, [0.25, 0.5, 0.75])
    groups = np.searchsorted(cutpoints, test_distance)
    correlations = [rank_correlation(test_sd[groups == j], test_error[groups == j])
                    for j in range(4) if (groups == j).sum() >= 10]
    correlations = [x for x in correlations if x is not None]
    results['score_diagnostics'] = dict(
        sd_error_rank=rank_correlation(test_sd, test_error),
        distance_error_rank=rank_correlation(test_distance, test_error),
        sd_error_rank_within_distance=float(np.median(correlations)) if correlations else None)
    return results
