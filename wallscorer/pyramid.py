"""The multi-scale pooling pyramid.

The pyramid peels the image apart one window size at a time.  At each scale
an opening removes bright detail narrower than the window and a closing
removes dark detail narrower than the window; whatever was removed is that
scale's band, and the smoothed image is what the next, wider scale sees.

Peeling in that order matters.  If every scale looked at the original image,
the wide windows would answer to the *gaps between* fine structures -- the
clean wall between two dust specks really is a bright ridge narrower than 65
pixels -- and the 65-pixel band would light up over the whole surface
instead of over a defect.  Because each scale only ever sees what the finer
scales left behind, the bands hold disjoint structure sizes and every
response sits on the structure that caused it.

Two maps come out of that decomposition: how many bands a pixel occupies
(persistence) and which band claims most of its contrast (dominant scale).
Together they are the representation the rest of the system reasons about.
"""

from dataclasses import dataclass

import numpy as np

from wallscorer.pooling import detail_response, pool_closing, pool_opening
from wallscorer.stats import EPS, robust_threshold


@dataclass(frozen=True)
class Pyramid:
    """Structure split into disjoint bands, one plane per window size."""

    scales: tuple[int, ...]
    dark: np.ndarray
    bright: np.ndarray
    span: np.ndarray
    total: np.ndarray

    def indices(self, scales):
        """Stack positions of the requested window sizes."""
        return [self.scales.index(int(scale)) for scale in scales]

    def band_total(self, stack, scales):
        """Contrast a subset of the bands holds, added up.

        The bands are disjoint, so summing them answers "how much structure
        of this size range is here" -- averaging would only dilute a defect
        that lives in one band by the bands it does not touch.
        """
        return stack[self.indices(scales)].sum(axis=0)


def build_pyramid(image, scales):
    """Peel an image into one structure band per window size."""
    dark, bright = [], []
    base = np.asarray(image, dtype=np.float32)
    for size in scales:
        opened = pool_opening(base, size)
        closed = pool_closing(opened, size)
        bright.append(base - opened)
        dark.append(closed - opened)
        base = closed
    span = np.stack(dark) + np.stack(bright)
    return Pyramid(
        scales=tuple(int(size) for size in scales),
        dark=np.stack(dark),
        bright=np.stack(bright),
        span=span,
        total=np.cumsum(span, axis=0),
    )


def scale_thresholds(stack, mask, lam, floor):
    """One activation cut per band, measured on the wall itself.

    The floor matters where a band is empty: on a smooth wall the median
    and the deviation both collapse to zero, and without it every trace of
    residual shading would clear a cut of nothing.  Because the bands hold
    disjoint structure sizes, clamping them cannot bias which band wins.
    """
    cuts = [robust_threshold(plane[mask], lam) for plane in stack]
    return np.maximum(np.asarray(cuts, dtype=np.float32), floor)


def activation(stack, thresholds):
    """Express every plane in units of its own activation cut."""
    return stack / np.maximum(thresholds, EPS)[:, None, None]


def persistence(active):
    """Fraction of scale bands in which a pixel stays active."""
    return active.mean(axis=0, dtype=np.float32)


def dominant_scale(active_stack, scales):
    """The window size that claims most of a pixel's contrast."""
    sizes = np.asarray(scales, dtype=np.int32)
    return sizes[active_stack.argmax(axis=0)]


def anisotropy(image, pairs):
    """Disagreement between pooling across and along each direction.

    A thin dark line is closed by a window laid across it and survives one
    laid along it; a round bump is closed by both, so it scores zero.
    """
    scores = []
    for width, length in pairs:
        horizontal = detail_response(image, (width, length))
        vertical = detail_response(image, (length, width))
        gap = np.abs(horizontal - vertical)
        scores.append(gap / (horizontal + vertical + EPS))
    return np.mean(scores, axis=0, dtype=np.float32)
