"""The scale decomposition and the maps derived from it."""

import numpy as np
import pytest

from wallscorer import pyramid as pyr
from wallscorer.config import load_config
from wallscorer.features import extract_features
from wallscorer.images import full_mask
from wallscorer.normalize import normalize_illumination

SCALES = (3, 5, 9, 17, 33, 65)


def _wall_with_blob(size):
    """A flat wall carrying one dark square of a chosen width."""
    image = np.ones((256, 256), dtype=np.float32) * 0.8
    start = 128 - size // 2
    image[start:start + size, start:start + size] = 0.3
    return image


@pytest.fixture(name="config")
def fixture_config():
    """The packaged default settings."""
    return load_config()


def test_bands_are_non_negative():
    """Every band holds a non-negative amount of structure."""
    pyramid = pyr.build_pyramid(_wall_with_blob(9), SCALES)
    assert pyramid.span.min() >= -1e-6


def test_total_is_the_running_sum_of_the_bands():
    """The cumulative map is the bands added up."""
    pyramid = pyr.build_pyramid(_wall_with_blob(9), SCALES)
    assert np.allclose(pyramid.total[-1], pyramid.span.sum(axis=0), atol=1e-5)


def test_bands_separate_structure_by_size():
    """A blob pays its contrast into the band that matches its width."""
    for width, expected in ((3, 5), (15, 17), (45, 65)):
        pyramid = pyr.build_pyramid(_wall_with_blob(width), SCALES)
        centre = pyramid.span[:, 128, 128]
        assert SCALES[int(centre.argmax())] == expected


def test_a_finer_band_stays_quiet_for_a_coarse_blob():
    """Structure wider than a window does not appear in its band."""
    pyramid = pyr.build_pyramid(_wall_with_blob(45), SCALES)
    assert pyramid.span[0, 128, 128] < 1e-3


def test_dark_and_bright_split_by_polarity():
    """A dark blob answers on the dark side only."""
    pyramid = pyr.build_pyramid(_wall_with_blob(9), SCALES)
    band = int(pyramid.span[:, 128, 128].argmax())
    assert pyramid.dark[band, 128, 128] > pyramid.bright[band, 128, 128]


def test_thresholds_never_fall_below_the_floor():
    """An empty band still needs a real amplitude to activate."""
    flat = np.full((64, 64), 0.5, dtype=np.float32)
    pyramid = pyr.build_pyramid(flat, SCALES)
    cuts = pyr.scale_thresholds(pyramid.span, full_mask(flat.shape), 3.0, 0.2)
    assert np.all(cuts >= 0.2)


def test_anisotropy_separates_lines_from_blobs():
    """A line prefers one direction; a square has no preference."""
    line = np.ones((128, 128), dtype=np.float32)
    line[:, 64] = 0.3
    blob = _wall_with_blob(5)
    pairs = ((1, 9), (1, 15), (3, 31))
    assert pyr.anisotropy(line, pairs)[40, 64] > 0.5
    assert pyr.anisotropy(blob, pairs)[128, 128] < 0.35


def test_clean_wall_activates_nothing(config):
    """A smooth surface produces no active band at all."""
    rng = np.random.default_rng(3)
    flat = 0.78 + rng.normal(0.0, 0.004, (256, 256)).astype(np.float32)
    image = np.repeat(flat[..., None], 3, axis=2)
    features = extract_features(image, full_mask(flat.shape), config)
    assert features.active.mean() < 1e-4


def test_normalization_flattens_a_lighting_gradient(config):
    """A lit wall and an evenly lit one look the same after flattening."""
    ramp = np.linspace(0.45, 0.95, 256, dtype=np.float32)
    lit = np.repeat(ramp[None, :], 256, axis=0)
    flat = np.full((256, 256), 0.7, dtype=np.float32)
    settings = (65, config.normalize.min_contrast)
    spread = normalize_illumination(lit, *settings).std()
    assert spread < 4.0 * normalize_illumination(flat, *settings).std() + 0.05


def test_dominant_scale_reads_back_a_kernel_size(config):
    """The dominant-scale map only ever holds configured window sizes."""
    image = np.repeat(_wall_with_blob(9)[..., None], 3, axis=2)
    features = extract_features(image, full_mask(image.shape), config)
    assert set(np.unique(features.dominant)) <= set(config.pyramid.scales)
