"""Max-pooling primitives.

Every spatial operator in WallScorer is derived from a single rectangular
max filter.  Minimum pooling is ``-max_pool(-image)``, so pooling, negation
and subtraction are the only tools in the box.

The detector does not read the raw pooled maximum.  ``max_pool(I) - I`` is
large on a crack, but it is equally large on the clean wall *beside* the
crack, because that wall pixel also has a brighter neighbour somewhere in
the window -- responses spread by half a window in every direction and any
mask built from them bleeds far past the defect.

Pairing the two poolings fixes that.  ``min_pool`` then ``max_pool`` -- a
grayscale closing -- fills in dark detail narrower than the window and
leaves everything else alone, so subtracting the image recovers exactly the
dark structures and nothing around them.  That difference is a top-hat, and
it is the response WallScorer actually measures.
"""

import numpy as np
from scipy.ndimage import maximum_filter1d


def as_kernel(size):
    """Return a ``(height, width)`` window from an int or a pair."""
    if isinstance(size, (int, np.integer)):
        return int(size), int(size)
    height, width = size
    return int(height), int(width)


def max_pool(image, size):
    """Local maximum over a rectangular window, keeping the input shape."""
    height, width = as_kernel(size)
    data = np.asarray(image, dtype=np.float32)
    if height > 1:
        data = maximum_filter1d(data, height, axis=0, mode="nearest")
    if width > 1:
        data = maximum_filter1d(data, width, axis=1, mode="nearest")
    return data


def min_pool(image, size):
    """Local minimum, obtained from max pooling on the negated image."""
    return -max_pool(-np.asarray(image, dtype=np.float32), size)


def pool_closing(image, size):
    """Grayscale closing: fills dark detail narrower than the window."""
    return min_pool(max_pool(image, size), size)


def pool_opening(image, size):
    """Grayscale opening: erases bright detail narrower than the window."""
    return max_pool(min_pool(image, size), size)


def dark_response(image, size):
    """Dark structures narrower than the window (a black top-hat)."""
    return pool_closing(image, size) - image


def bright_response(image, size):
    """Bright structures narrower than the window (a white top-hat)."""
    return image - pool_opening(image, size)


def detail_response(image, size):
    """Structures narrower than the window, of either polarity."""
    return dark_response(image, size) + bright_response(image, size)


def local_range(image, size):
    """Peak-to-peak contrast inside the window."""
    return max_pool(image, size) - min_pool(image, size)


def dilate(mask, size):
    """Binary dilation, i.e. max pooling of a 0/1 image."""
    return max_pool(mask.astype(np.float32), size) > 0.5


def erode(mask, size):
    """Binary erosion, i.e. min pooling of a 0/1 image."""
    return min_pool(mask.astype(np.float32), size) > 0.5


def fill_gaps(mask, size):
    """Binary closing: joins parts that a thin break separated."""
    return erode(dilate(mask, size), size)


def drop_specks(mask, size):
    """Binary opening: removes islands smaller than the window."""
    return dilate(erode(mask, size), size)


def boundary(mask):
    """One-pixel outline drawn just outside a binary mask."""
    return dilate(mask, 3) & ~mask
