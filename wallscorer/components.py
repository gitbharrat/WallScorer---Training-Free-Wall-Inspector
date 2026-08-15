"""Connected components and the geometry that describes them."""

import math
from dataclasses import dataclass, replace

import numpy as np
from scipy.ndimage import find_objects, label

from wallscorer.pooling import erode
from wallscorer.stats import EPS, percentile, ratio

DISC_AREA = math.pi / 4.0
NEIGHBOURHOOD = np.ones((3, 3), dtype=int)
UNIFORM_VARIANCE = 1.0 / 12.0
BAND_SHARE = 0.10


@dataclass(frozen=True)
class Component:
    """One connected anomaly: where it is, its crop mask, its measurements."""

    index: int
    window: tuple
    local_mask: np.ndarray
    metrics: dict

    def __getitem__(self, key):
        """Read one measurement by name."""
        return self.metrics[key]

    @property
    def area(self):
        """Pixel count."""
        return int(self.local_mask.sum())

    @property
    def bbox(self):
        """Bounding box as ``(top, left, bottom, right)``."""
        rows, cols = self.window
        return int(rows.start), int(cols.start), int(rows.stop), int(cols.stop)

    def mask(self, shape):
        """Rebuild the full-frame mask."""
        canvas = np.zeros(shape[:2], dtype=bool)
        canvas[self.window] = self.local_mask
        return canvas


def with_metrics(component, metrics):
    """Copy a component with a replacement measurement table."""
    return replace(component, metrics=metrics)


def _extents(local_mask):
    """Principal length and width of a blob, in pixels."""
    rows, cols = np.nonzero(local_mask)
    centred = np.stack([rows - rows.mean(), cols - cols.mean()])
    covariance = centred @ centred.T / max(centred.shape[1], 1)
    minor, major = np.linalg.eigvalsh(covariance)
    minor = max(float(minor), UNIFORM_VARIANCE)
    major = max(float(major), UNIFORM_VARIANCE)
    return math.sqrt(12.0 * major), math.sqrt(12.0 * minor)


def _perimeter(local_mask):
    """Count of mask pixels that touch the outside."""
    padded = np.pad(local_mask, 1)
    inner = erode(padded, 3)[1:-1, 1:-1]
    return float((local_mask & ~inner).sum())


def _shape_metrics(local_mask):
    """Geometry that does not depend on the pooling responses.

    ``slenderness`` is the one to watch for cracks.  Elongation describes a
    single straight run well but collapses towards one as soon as a crack
    branches and starts spreading in two directions.  Twice the area over
    the perimeter stays at the true width of the line however much the
    network wanders, so length over that width keeps saying "thin and long"
    for a branching crack and "broad" for a blob.
    """
    length, width = _extents(local_mask)
    area = float(local_mask.sum())
    rows, cols = local_mask.shape
    reach = float(max(rows, cols))
    perimeter = _perimeter(local_mask)
    thickness = ratio(2.0 * area, perimeter)
    return {
        "area": area,
        "length": length,
        "width": width,
        "elongation": ratio(length, width),
        "thickness": thickness,
        "slenderness": ratio(length, thickness),
        "fill_ratio": ratio(area, rows * cols),
        "compactness": min(ratio(area, DISC_AREA * reach * reach), 1.0),
        "perimeter": perimeter,
    }


def band_profile(window, local_mask, features):
    """Share of a component's contrast held by each scale band."""
    bands = features.pyramid.span[(slice(None),) + window][:, local_mask]
    energy = bands.sum(axis=1)
    return energy / (energy.sum() + EPS)


def _response_metrics(window, local_mask, features):
    """What the pooling pyramid says about one component.

    The band profile answers both scale questions at once: the band holding
    the most contrast is the feature's own size, and the number of bands
    holding a real share is how far its sizes spread -- a speck pays into
    one band, orange peel spreads across the fine ones.

    ``strength`` is read from the raw contrast map at that band rather than
    from the normalized pyramid.  Normalization puts every surface on the
    same footing, which is what makes detection lighting-proof, but it would
    also make a faint bloom and a deep gouge look equally severe.
    """

    def inside(field):
        return field[window][local_mask]

    share = band_profile(window, local_mask, features)
    band = int(share.argmax())
    return {
        "strength": percentile(inside(features.contrast[band]), 95),
        "response": percentile(inside(features.activation[band]), 95),
        "persistence": float((share >= BAND_SHARE).mean()),
        "anisotropy": float(inside(features.anisotropy).mean()),
        "dark_share": float(inside(features.dark_share).mean()),
        "dominant_scale": float(features.pyramid.scales[band]),
    }


def context_metrics(metrics, features):
    """Measurements expressed relative to the frame and the wall."""
    height, width = features.shape
    largest = max(features.pyramid.scales)
    return {
        "area_fraction": ratio(metrics["area"], features.wall_area),
        "length_fraction": ratio(metrics["length"], math.hypot(height, width)),
        "scale_fraction": ratio(metrics["dominant_scale"], largest),
    }


def describe(index, window, local_mask, features):
    """Measure one connected anomaly."""
    metrics = _shape_metrics(local_mask)
    metrics.update(_response_metrics(window, local_mask, features))
    metrics.update(context_metrics(metrics, features))
    return Component(index, window, local_mask, metrics)


def label_regions(mask):
    """Label a binary map using eight-way connectivity."""
    return label(mask, structure=NEIGHBOURHOOD)


def extract_components(mask, features, min_area):
    """Describe every connected anomaly that is larger than ``min_area``."""
    labels, count = label_regions(mask)
    if count == 0:
        return []
    found = []
    for index, window in enumerate(find_objects(labels), start=1):
        local = labels[window] == index
        if local.sum() >= min_area:
            found.append(describe(index, window, local, features))
    return found
