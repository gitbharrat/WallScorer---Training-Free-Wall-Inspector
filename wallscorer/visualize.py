"""Pictures of what the inspector saw."""

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from wallscorer.classify import DEFECT_KINDS, KIND_INDEX
from wallscorer.components import band_profile
from wallscorer.images import to_gray, to_rgb
from wallscorer.severity import BANDS

matplotlib.use("Agg")

KIND_COLORS = {
    "crack": (0.90, 0.16, 0.22),
    "orange_peel": (0.98, 0.62, 0.12),
    "dust": (0.20, 0.70, 0.95),
    "rough_plaster": (0.60, 0.35, 0.85),
    "unknown": (0.55, 0.55, 0.55),
}
BAND_COLORS = {
    "low": (0.30, 0.75, 0.40),
    "medium": (0.98, 0.72, 0.10),
    "high": (0.90, 0.16, 0.22),
}


def colorize(field, cmap="inferno", vmax=1.0):
    """Turn a scalar map into an RGB image."""
    scaled = np.clip(np.asarray(field) / max(vmax, 1e-6), 0.0, 1.0)
    return matplotlib.colormaps[cmap](scaled)[..., :3].astype(np.float32)


def blend(base, layer, alpha):
    """Alpha-blend an overlay onto a base image."""
    return np.clip(base * (1.0 - alpha) + layer * alpha, 0.0, 1.0)


def dim(image, amount=0.3):
    """A washed-out copy of the image, used as a backdrop for overlays."""
    gray = to_rgb(to_gray(image))
    return blend(gray, np.ones_like(gray), amount)


def _painted(codes, palette, lookup):
    """Colour an index map using a palette keyed by name."""
    canvas = np.zeros(codes.shape + (3,), dtype=np.float32)
    for name, code in lookup.items():
        canvas[codes == code] = palette[name]
    return canvas


def _over_photo(rgb, codes, palette, lookup, alpha):
    """Draw a coloured index map over a dimmed photograph."""
    backdrop = dim(rgb)
    layer = _painted(codes, palette, lookup)
    return np.where((codes > 0)[..., None], blend(backdrop, layer, alpha), backdrop)


def defect_overlay(result, alpha=0.55):
    """Every defect drawn on the photograph in its own colour."""
    lookup = {kind: KIND_INDEX[kind] for kind in DEFECT_KINDS}
    return _over_photo(
        result.features.rgb, result.type_map, KIND_COLORS, lookup, alpha
    )


def severity_overlay(result, alpha=0.6):
    """Defects coloured green, amber or red by severity band."""
    lookup = {band: index + 1 for index, band in enumerate(BANDS)}
    return _over_photo(
        result.features.rgb, result.severity_map, BAND_COLORS, lookup, alpha
    )


def roughness_heatmap(result):
    """Smooth to rough, as a heat map."""
    return colorize(result.roughness, "inferno")


def dominant_scale_map(features):
    """The pooling window that claims each pixel's contrast.

    This is the picture that says what the pyramid is for: fine texture and
    coarse relief fall into different colours before anything has been
    classified at all.
    """
    scales = np.asarray(features.pyramid.scales, dtype=np.float32)
    steps = np.log2(scales / scales[0])
    index = np.searchsorted(scales, features.dominant)
    normalized = (steps / steps[-1])[index]
    silent = ~features.active.any(axis=0) | ~features.mask
    return np.where(silent[..., None], 1.0, colorize(normalized, "viridis"))


def band_image(features, band):
    """One band of the pyramid, scaled for display."""
    plane = features.pyramid.span[band]
    return colorize(plane, "magma", vmax=max(float(plane.max()), 1e-3))


def pyramid_figure(features, path):
    """A row of band responses, one panel per pooling window."""
    scales = features.pyramid.scales
    figure, axes = plt.subplots(1, len(scales), figsize=(2.6 * len(scales), 3.0))
    for index, (axis, size) in enumerate(zip(axes, scales)):
        axis.imshow(band_image(features, index))
        axis.set_title(f"{size} x {size}")
        axis.axis("off")
    figure.suptitle("structure claimed by each pooling window")
    figure.tight_layout()
    figure.savefig(path, dpi=110)
    plt.close(figure)


def response_curve(defect, features, path):
    """How one defect's contrast is spread across the pooling scales."""
    component = defect.component
    share = band_profile(component.window, component.local_mask, features)
    scales = features.pyramid.scales
    figure, axis = plt.subplots(figsize=(4.6, 3.0))
    axis.plot(range(len(scales)), share, marker="o", color="#d94f1e")
    axis.set_xticks(range(len(scales)))
    axis.set_xticklabels(scales)
    axis.set_xlabel("pool scale (px)")
    axis.set_ylabel("share of contrast")
    axis.set_title(f"{defect.kind} -- peaks at {defect.dominant_scale} px")
    axis.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=110)
    plt.close(figure)
