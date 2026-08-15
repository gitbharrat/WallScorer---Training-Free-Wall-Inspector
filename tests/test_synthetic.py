"""The generators, which must produce exactly the ground truth they claim."""

import numpy as np
import pytest

from wallscorer import synthetic as syn

SHAPE = (256, 256)


@pytest.mark.parametrize("kind", ["orange_peel", "dust", "crack", "rough_plaster"])
def test_every_sample_carries_a_mask(kind):
    """A generated defect always comes with the pixels it touched."""
    sample = syn.make_sample(kind, "medium", seed=1, shape=SHAPE)
    assert sample.mask.shape == SHAPE
    assert sample.mask.any()
    assert sample.kind == kind


@pytest.mark.parametrize("kind", ["orange_peel", "dust", "crack", "rough_plaster"])
def test_generation_is_reproducible(kind):
    """The same seed produces the same wall, so results are comparable."""
    first = syn.make_sample(kind, "medium", seed=4, shape=SHAPE)
    second = syn.make_sample(kind, "medium", seed=4, shape=SHAPE)
    assert np.array_equal(first.image, second.image)
    assert np.array_equal(first.mask, second.mask)


def test_a_clean_sample_has_an_empty_mask():
    """Nothing is marked on an untouched wall."""
    sample = syn.make_sample("clean", seed=1, shape=SHAPE)
    assert not sample.mask.any()


def test_images_stay_inside_the_display_range():
    """Generated walls remain valid images."""
    for kind in ("orange_peel", "dust", "crack", "rough_plaster"):
        sample = syn.make_sample(kind, "high", seed=2, shape=SHAPE)
        assert sample.image.min() >= 0.0
        assert sample.image.max() <= 1.0


def test_defects_only_change_pixels_inside_their_mask():
    """The mask is the truth: away from it the wall is untouched.

    The tolerance leaves room for the feathering that softens a crack's
    edge, which is exactly as wide as the blur that produced it.
    """
    base = syn.clean_wall(SHAPE, seed=6)
    sample = syn.crack(base, "high", seed=6)
    untouched = ~syn.dilate(sample.mask, 9)
    assert np.allclose(sample.image[untouched], base[untouched], atol=2e-3)


def test_severity_levels_are_ordered_by_amplitude():
    """A higher level really does disturb the wall more."""
    base = syn.clean_wall(SHAPE, seed=7)
    spread = [
        float(np.abs(syn.orange_peel(base, level, seed=7).image - base).mean())
        for level in syn.LEVELS
    ]
    assert spread[0] < spread[1] < spread[2]


def test_dust_places_the_requested_number_of_particles():
    """The generator records how many specks it actually drew."""
    sample = syn.dust(syn.clean_wall(SHAPE, seed=8), "low", seed=8)
    assert sample.meta["count"] == syn.DUST_COUNT["low"]


def test_a_mixed_wall_records_a_mask_per_defect():
    """Mixed samples keep the ground truth of each defect separately."""
    sample = syn.mixed_sample(seed=2, shape=SHAPE)
    assert set(sample.meta["masks"]) == {"orange_peel", "dust", "crack"}
