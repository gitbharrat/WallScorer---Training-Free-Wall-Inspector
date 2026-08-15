"""Dust and specks: found, but never treated as serious."""

import pytest

from wallscorer import synthetic as syn
from wallscorer.classify import DUST
from wallscorer.components import label_regions
from wallscorer.images import resize_mask
from wallscorer.pipeline import inspect_wall

SEEDS = (1, 2, 3)


def _component_recall(predicted, truth):
    """Share of generated specks the prediction actually landed on."""
    labels, count = label_regions(resize_mask(truth, predicted.shape))
    if count == 0:
        return 0.0
    found = sum(
        1 for index in range(1, count + 1) if (predicted & (labels == index)).any()
    )
    return found / count


@pytest.mark.parametrize("seed", SEEDS)
def test_specks_are_found(seed):
    """Every generated speck is reported somewhere."""
    sample = syn.make_sample("dust", "low", seed=seed)
    result = inspect_wall(sample.image)
    assert _component_recall(result.type_map > 0, sample.mask) > 0.8


@pytest.mark.parametrize("seed", SEEDS)
def test_specks_are_named_dust(seed):
    """Small isolated blobs are called dust."""
    sample = syn.make_sample("dust", "low", seed=seed)
    result = inspect_wall(sample.image)
    assert result.surface == DUST


def test_dust_stays_low_severity_despite_high_contrast():
    """A pitch-black speck answers strongly but is still not serious.

    This is the case that motivates the whole severity design: raw response
    is huge, extent is nothing, and the verdict has to follow the extent.
    """
    sample = syn.make_sample("dust", "low", seed=1)
    result = inspect_wall(sample.image)
    assert result.dominant.metrics["strength"] > 0.15
    assert result.overall_severity == "low"


def test_dust_lives_in_the_finest_bands():
    """Specks stop answering once the windows grow."""
    sample = syn.make_sample("dust", "low", seed=1)
    result = inspect_wall(sample.image)
    assert result.dominant_scale <= 9


def test_dust_covers_almost_no_wall():
    """Specks claim a negligible share of the surface."""
    sample = syn.make_sample("dust", "low", seed=1)
    result = inspect_wall(sample.image)
    assert result.affected_fraction < 0.02


def test_scattered_specks_do_not_become_a_texture():
    """Isolated blobs never group into an orange-peel region."""
    sample = syn.make_sample("dust", "medium", seed=2)
    result = inspect_wall(sample.image)
    assert "orange_peel" not in result.counts
