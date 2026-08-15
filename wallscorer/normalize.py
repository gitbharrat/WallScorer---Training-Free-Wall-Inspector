"""Illumination flattening.

Uneven lighting is the main source of false roughness: a wall lit from the
side has a large intensity gradient but no surface defect.  A single pair of
wide pooling windows measures the local floor and ceiling of the image, and
rescaling by that band removes slow shading while leaving small structures
untouched.

``min_contrast`` is what stops the trick from backfiring.  On a genuinely
smooth wall the local band is nearly empty, and dividing by it would blow
sensor noise up into texture, so the divisor is never allowed below that
floor.
"""

import numpy as np

from wallscorer.pooling import max_pool, min_pool


def local_band(gray, size):
    """Return the local floor and ceiling of the image."""
    return min_pool(gray, size), max_pool(gray, size)


def normalize_illumination(gray, size, min_contrast):
    """Rescale each pixel against its local intensity band."""
    lower, upper = local_band(gray, size)
    span = np.maximum(upper - lower, min_contrast)
    return np.clip((gray - lower) / span, 0.0, 1.0)


def shading(gray, size):
    """The slow illumination component that normalization removes."""
    lower, upper = local_band(gray, size)
    return 0.5 * (lower + upper)
