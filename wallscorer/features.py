"""Per-pixel feature maps, computed once and shared by every later stage."""

from dataclasses import dataclass

import numpy as np

from wallscorer import pyramid as pyr
from wallscorer.images import to_gray
from wallscorer.normalize import normalize_illumination
from wallscorer.pooling import erode, local_range
from wallscorer.stats import EPS


@dataclass(frozen=True)
class WallFeatures:
    """Everything the rule engine is allowed to look at."""

    rgb: np.ndarray
    norm: np.ndarray
    mask: np.ndarray
    pyramid: pyr.Pyramid
    activation: np.ndarray
    active: np.ndarray
    persistence: np.ndarray
    dominant: np.ndarray
    anisotropy: np.ndarray
    dark_share: np.ndarray
    contrast: np.ndarray
    micro: np.ndarray
    macro: np.ndarray

    @property
    def shape(self):
        """Height and width of the analysed frame."""
        return self.norm.shape

    @property
    def wall_area(self):
        """Number of wall pixels."""
        return int(self.mask.sum())


def analysis_mask(mask, margin):
    """Pull the wall mask in from the frame edge.

    Pooling has to invent values past the border, so a strip half a window
    wide carries structure that is not on the wall.  Trimming it keeps those
    artefacts out of the statistics and out of the results.
    """
    trimmed = erode(mask, margin)
    return trimmed if trimmed.any() else mask


def _dark_share(pyramid):
    """Whether a pixel is mostly darker or mostly brighter than its ring."""
    dark = pyramid.dark.mean(axis=0)
    bright = pyramid.bright.mean(axis=0)
    return dark / (dark + bright + EPS)


def extract_features(rgb, mask, config):
    """Build the pooling pyramid and the maps derived from it.

    A pixel is active in a band when that band's contrast beats the wall's
    own statistics there, floored by an absolute amplitude so that a smooth
    wall cannot turn its sensor noise into texture.
    """
    gray = to_gray(rgb)
    scales = config.pyramid.scales
    wall = analysis_mask(mask, max(scales))
    norm = normalize_illumination(
        gray,
        config.normalize.illumination_scale,
        config.normalize.min_contrast,
    )
    pyramid = pyr.build_pyramid(norm, scales)
    thresholds = pyr.scale_thresholds(
        pyramid.span, wall, config.detect.mad_lambda, config.detect.min_amplitude
    )
    activation = pyr.activation(pyramid.span, thresholds)
    active = activation > 1.0
    return WallFeatures(
        rgb=rgb,
        norm=norm,
        mask=wall,
        pyramid=pyramid,
        activation=activation,
        active=active,
        persistence=pyr.persistence(active),
        dominant=pyr.dominant_scale(activation, scales),
        anisotropy=pyr.anisotropy(norm, config.pyramid.directional_pairs),
        dark_share=_dark_share(pyramid),
        contrast=np.stack([local_range(gray, size) for size in scales]),
        micro=pyramid.band_total(pyramid.span, config.pyramid.micro_scales),
        macro=pyramid.band_total(pyramid.span, config.pyramid.macro_scales),
    )


def roughness_map(features, detect):
    """Fine-scale texture, weighted by how many bands it spans.

    Only pixels that actually stood out are counted.  The top-hats answer
    faintly to sensor noise everywhere, and letting that leak in would give
    a spotless wall a roughness reading it has not earned.
    """
    weight = detect.persistence_floor + (1.0 - detect.persistence_floor) * (
        features.persistence
    )
    scaled = np.clip(features.micro / detect.roughness_reference, 0.0, 1.0)
    live = features.active.any(axis=0) & features.mask
    return np.where(live, scaled * weight, 0.0).astype(np.float32)
