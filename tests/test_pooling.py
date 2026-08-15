"""The pooling primitives and the identities the rest of the code assumes."""

import numpy as np
import pytest

from wallscorer import pooling


@pytest.fixture(name="patch")
def fixture_patch():
    """A small deterministic image."""
    rng = np.random.default_rng(0)
    return rng.random((32, 32)).astype(np.float32)


def test_max_pool_keeps_shape(patch):
    """Pooling never changes the frame size."""
    assert pooling.max_pool(patch, 5).shape == patch.shape


def test_max_pool_matches_brute_force():
    """The separable filter agrees with an explicit window maximum."""
    image = np.arange(25, dtype=np.float32).reshape(5, 5)
    pooled = pooling.max_pool(image, 3)
    assert pooled[2, 2] == image[1:4, 1:4].max()


def test_min_pool_is_negated_max_pool(patch):
    """Minimum pooling is max pooling on the negated image."""
    expected = -pooling.max_pool(-patch, 7)
    assert np.allclose(pooling.min_pool(patch, 7), expected)


def test_min_pool_never_exceeds_max_pool(patch):
    """The local band is always the right way round."""
    assert np.all(pooling.min_pool(patch, 5) <= pooling.max_pool(patch, 5))


def test_local_range_is_dark_plus_bright_of_raw_pooling(patch):
    """max - min decomposes into the two one-sided residuals."""
    dark = pooling.max_pool(patch, 5) - patch
    bright = patch - pooling.min_pool(patch, 5)
    assert np.allclose(pooling.local_range(patch, 5), dark + bright)


def test_top_hats_are_non_negative(patch):
    """Closing never darkens and opening never brightens."""
    assert pooling.dark_response(patch, 5).min() >= -1e-6
    assert pooling.bright_response(patch, 5).min() >= -1e-6


def test_top_hat_finds_a_speck_and_ignores_its_surroundings():
    """A dark speck answers; the clean wall beside it does not."""
    image = np.ones((64, 64), dtype=np.float32)
    image[32, 32] = 0.2
    response = pooling.dark_response(image, 9)
    assert response[32, 32] > 0.7
    assert response[32, 45] < 1e-3


def test_top_hat_ignores_structures_wider_than_the_window():
    """A broad dark region survives the closing, so it is not detail."""
    image = np.ones((64, 64), dtype=np.float32)
    image[10:50, 10:50] = 0.3
    assert pooling.dark_response(image, 5)[30, 30] < 1e-3


def test_span_grows_with_the_window():
    """Nested windows swallow progressively more structure."""
    image = np.ones((64, 64), dtype=np.float32)
    image[30:34, 30:34] = 0.2
    narrow = pooling.detail_response(image, 3)[31, 31]
    wide = pooling.detail_response(image, 17)[31, 31]
    assert wide >= narrow


def test_rectangular_kernels_are_directional():
    """A vertical line is closed across but not along."""
    image = np.ones((64, 64), dtype=np.float32)
    image[:, 32] = 0.2
    across = pooling.dark_response(image, (1, 9))[20, 32]
    along = pooling.dark_response(image, (9, 1))[20, 32]
    assert across > 0.7
    assert along < 1e-3


def test_binary_morphology_round_trips():
    """Dilation grows a mask and erosion takes it back."""
    mask = np.zeros((32, 32), dtype=bool)
    mask[16, 16] = True
    grown = pooling.dilate(mask, 5)
    assert grown.sum() == 25
    assert pooling.erode(grown, 5).sum() == 1


def test_fill_gaps_joins_a_broken_line():
    """Closing bridges a one-pixel break."""
    mask = np.zeros((16, 16), dtype=bool)
    mask[8, 2:7] = True
    mask[8, 8:13] = True
    assert pooling.fill_gaps(mask, 3)[8, 7]


def test_drop_specks_removes_an_isolated_pixel():
    """Opening deletes anything narrower than the window."""
    mask = np.zeros((16, 16), dtype=bool)
    mask[8, 8] = True
    assert not pooling.drop_specks(mask, 3).any()


def test_as_kernel_accepts_ints_and_pairs():
    """Windows may be square or rectangular."""
    assert pooling.as_kernel(5) == (5, 5)
    assert pooling.as_kernel((3, 9)) == (3, 9)
