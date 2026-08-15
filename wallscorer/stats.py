"""Robust statistics.

Thresholds are always derived from the wall in front of the camera rather
than from a global constant, so every cut is expressed as a median plus a
multiple of the median absolute deviation.
"""

import numpy as np

EPS = 1e-6
MAD_TO_SIGMA = 1.4826


def center_spread(values):
    """Return the median and the MAD (rescaled to a standard deviation)."""
    data = np.asarray(values, dtype=np.float32).ravel()
    if data.size == 0:
        return 0.0, 0.0
    center = float(np.median(data))
    spread = float(np.median(np.abs(data - center))) * MAD_TO_SIGMA
    return center, spread


def robust_threshold(values, lam):
    """The wall-relative cut ``median + lam * MAD``."""
    center, spread = center_spread(values)
    return center + lam * spread


def percentile(values, quantile):
    """Percentile of a sample, tolerant of empty input."""
    data = np.asarray(values, dtype=np.float32).ravel()
    if data.size == 0:
        return 0.0
    return float(np.percentile(data, quantile))


def ratio(numerator, denominator):
    """Division that degrades to zero instead of raising."""
    return float(numerator) / (float(denominator) + EPS)


def saturate(value, reference):
    """Map ``value`` onto [0, 1] where ``reference`` counts as full scale."""
    return float(np.clip(ratio(value, reference), 0.0, 1.0))
