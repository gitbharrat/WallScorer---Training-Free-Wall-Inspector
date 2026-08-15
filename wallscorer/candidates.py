"""Turning pooled responses into candidate regions."""

from wallscorer.pooling import fill_gaps


def anomaly_mask(features, detect):
    """Wall pixels that stand out from the wall at some pooling scale."""
    raw = features.active.any(axis=0) & features.mask
    return fill_gaps(raw, detect.closing_size) & features.mask


def coverage(mask, features):
    """Fraction of the wall covered by a binary map."""
    return float(mask.sum()) / max(features.wall_area, 1)
