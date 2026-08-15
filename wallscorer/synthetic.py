"""Procedural wall surfaces that come with their own ground truth.

None of this is used to fit the detector -- there is nothing to fit.  The
generators exist so that segmentation and severity can be measured against a
mask that is known exactly, without anyone labelling an image by hand.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import gaussian_filter

from wallscorer.pooling import dilate, max_pool

LEVELS = ("low", "medium", "high")
WALL_TINT = np.array([0.99, 0.98, 0.95], dtype=np.float32)
EPS = 1e-6

PEEL_AMPLITUDE = {"low": 0.030, "medium": 0.045, "high": 0.085}
PEEL_SCALE = {"low": 5, "medium": 7, "high": 9}
DUST_COUNT = {"low": 12, "medium": 45, "high": 140}
CRACK_DEPTH = {"low": 0.14, "medium": 0.22, "high": 0.38}
CRACK_WIDTH = {"low": 2, "medium": 3, "high": 5}
PLASTER_AMPLITUDE = {"low": 0.045, "medium": 0.06, "high": 0.10}


@dataclass(frozen=True)
class Sample:
    """A generated image together with everything known about it."""

    image: np.ndarray
    mask: np.ndarray
    kind: str
    level: str
    meta: dict = field(default_factory=dict)


def _shading(shape, rng, amplitude=0.10):
    """A slow illumination gradient: the thing normalization must remove."""
    rows = np.linspace(-1.0, 1.0, shape[0])[:, None]
    cols = np.linspace(-1.0, 1.0, shape[1])[None, :]
    slope_y, slope_x = rng.uniform(-1.0, 1.0, 2)
    curve = rng.uniform(0.0, 1.0)
    field_map = slope_y * rows + slope_x * cols - curve * (rows**2 + cols**2)
    return amplitude * (field_map - field_map.mean())


def _tinted(gray, tint=WALL_TINT):
    """Give a grayscale surface a paint colour."""
    return np.clip(gray[..., None] * tint, 0.0, 1.0).astype(np.float32)


def clean_wall(shape=(512, 512), seed=0, brightness=0.78, noise=0.004):
    """A smooth painted wall: slow shading plus a little sensor noise."""
    rng = np.random.default_rng(seed)
    gray = brightness + _shading(shape, rng) + rng.normal(0.0, noise, shape)
    return _tinted(np.clip(gray, 0.0, 1.0))


def bump_field(shape, rng, scale, blur=1.0):
    """Round bumps of a chosen size, placed with the pooling primitive.

    A pixel that equals its own pooled maximum is a local peak, so peaks
    land about one window apart; growing them gives a field whose bump size
    and spacing both follow the window.
    """
    noise = rng.random(shape).astype(np.float32)
    peaks = max_pool(noise, scale) <= noise
    blobs = gaussian_filter(dilate(peaks, max(scale // 2, 2)).astype(np.float32), blur)
    return (blobs - blobs.mean()) / (blobs.std() + EPS)


def patch_mask(shape, rng, coverage=0.35):
    """An elliptical wall region, so part of the frame stays clean."""
    rows = np.arange(shape[0])[:, None]
    cols = np.arange(shape[1])[None, :]
    centre = rng.uniform(0.3, 0.7, 2) * shape
    radius = np.sqrt(coverage / np.pi) * np.array(shape) * rng.uniform(1.0, 1.3)
    distance = ((rows - centre[0]) / radius[0]) ** 2
    distance = distance + ((cols - centre[1]) / radius[1]) ** 2
    return distance <= 1.0


def orange_peel(base, level="medium", seed=0):
    """Dense repeated micro bumps over part of the wall."""
    rng = np.random.default_rng(seed)
    shape = base.shape[:2]
    region = patch_mask(shape, rng)
    texture = bump_field(shape, rng, PEEL_SCALE[level]) * PEEL_AMPLITUDE[level]
    image = np.clip(base + (texture * region)[..., None], 0.0, 1.0)
    meta = {"amplitude": PEEL_AMPLITUDE[level], "scale": PEEL_SCALE[level]}
    return Sample(image.astype(np.float32), region, "orange_peel", level, meta)


def dust(base, level="medium", seed=0):
    """Isolated compact specks scattered over the wall."""
    rng = np.random.default_rng(seed)
    shape = base.shape[:2]
    count = DUST_COUNT[level]
    seeds = np.zeros(shape, dtype=bool)
    rows = rng.integers(2, shape[0] - 2, count)
    cols = rng.integers(2, shape[1] - 2, count)
    seeds[rows, cols] = True
    mask = dilate(seeds, int(rng.integers(2, 4)))
    contrast = rng.uniform(0.25, 0.6)
    image = np.where(mask[..., None], base * (1.0 - contrast), base)
    meta = {"count": count, "contrast": float(contrast)}
    return Sample(image.astype(np.float32), mask, "dust", level, meta)


def rough_plaster(base, level="medium", seed=0):
    """Broad, coarse unevenness rather than fine texture."""
    rng = np.random.default_rng(seed)
    shape = base.shape[:2]
    region = patch_mask(shape, rng, coverage=0.45)
    relief = bump_field(shape, rng, 41, blur=6.0) * PLASTER_AMPLITUDE[level]
    image = np.clip(base + (relief * region)[..., None], 0.0, 1.0)
    meta = {"amplitude": PLASTER_AMPLITUDE[level]}
    return Sample(image.astype(np.float32), region, "rough_plaster", level, meta)


def _walk(shape, rng, steps, start=None, angle=None):
    """A wandering centre line used as a crack skeleton."""
    height, width = shape
    row, col = start if start else rng.uniform(0.2, 0.8, 2) * shape
    heading = angle if angle is not None else rng.uniform(0.0, 2.0 * np.pi)
    points = []
    for _ in range(steps):
        heading += rng.normal(0.0, 0.22)
        row += 2.0 * np.sin(heading)
        col += 2.0 * np.cos(heading)
        if not (0 <= row < height and 0 <= col < width):
            break
        points.append((int(row), int(col)))
    return points


def _draw(points, shape):
    """Rasterize a centre line into a boolean mask."""
    line = np.zeros(shape, dtype=bool)
    if points:
        rows, cols = np.asarray(points).T
        line[rows, cols] = True
    return line


def _crack_skeleton(shape, rng, steps, branches):
    """A main crack plus a few branches leaving it."""
    trunk = _walk(shape, rng, steps)
    line = _draw(trunk, shape)
    for _ in range(branches):
        if len(trunk) < 8:
            break
        start = trunk[int(rng.integers(4, len(trunk)))]
        angle = rng.uniform(0.0, 2.0 * np.pi)
        line |= _draw(_walk(shape, rng, steps // 3, start, angle), shape)
    return line


def crack(base, level="medium", seed=0):
    """A dark, branching, variable-width fracture line."""
    rng = np.random.default_rng(seed)
    shape = base.shape[:2]
    steps = int(min(shape) * rng.uniform(0.6, 1.2))
    line = _crack_skeleton(shape, rng, steps, branches=int(rng.integers(1, 4)))
    mask = dilate(line, CRACK_WIDTH[level])
    depth = gaussian_filter(mask.astype(np.float32), 0.8) * CRACK_DEPTH[level]
    image = np.clip(base * (1.0 - depth[..., None]), 0.0, 1.0)
    meta = {"depth": CRACK_DEPTH[level], "width": CRACK_WIDTH[level]}
    return Sample(image.astype(np.float32), mask, "crack", level, meta)


GENERATORS = {
    "orange_peel": orange_peel,
    "dust": dust,
    "crack": crack,
    "rough_plaster": rough_plaster,
}


def make_sample(kind, level="medium", seed=0, shape=(512, 512), base=None):
    """Generate one labelled sample of the requested defect type."""
    wall = clean_wall(shape, seed) if base is None else base
    if kind == "clean":
        return Sample(wall, np.zeros(wall.shape[:2], dtype=bool), "clean", level)
    return GENERATORS[kind](wall, level, seed)


def mixed_sample(seed=0, shape=(512, 512)):
    """One wall carrying orange peel, dust and a crack at once."""
    wall = clean_wall(shape, seed)
    peel = orange_peel(wall, "medium", seed)
    speckled = dust(peel.image, "low", seed + 1)
    cracked = crack(speckled.image, "medium", seed + 2)
    masks = {"orange_peel": peel.mask, "dust": speckled.mask, "crack": cracked.mask}
    combined = peel.mask | speckled.mask | cracked.mask
    return Sample(cracked.image, combined, "mixed", "medium", {"masks": masks})
