"""Orange-peel texture: a population of bumps, not a list of defects."""

import numpy as np
import pytest

from wallscorer import synthetic as syn
from wallscorer.classify import ORANGE_PEEL
from wallscorer.images import resize_mask
from wallscorer.pipeline import inspect_wall

SEEDS = (1, 2, 3)


def _iou(predicted, truth):
    """Pixel agreement between a prediction and the ground truth."""
    fitted = resize_mask(truth, predicted.shape)
    union = (predicted | fitted).sum()
    return float((predicted & fitted).sum()) / float(union or 1)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("level", ["low", "medium", "high"])
def test_orange_peel_is_named_correctly(level, seed):
    """Repeated micro bumps are reported as one texture."""
    sample = syn.make_sample("orange_peel", level, seed=seed)
    result = inspect_wall(sample.image)
    assert result.surface == ORANGE_PEEL


@pytest.mark.parametrize("seed", SEEDS)
def test_texture_region_matches_the_patch(seed):
    """The reported region covers the patch the bumps were painted on."""
    sample = syn.make_sample("orange_peel", "medium", seed=seed)
    result = inspect_wall(sample.image)
    assert _iou(result.mask_of(ORANGE_PEEL), sample.mask) > 0.6


def test_texture_is_one_region_not_many_specks():
    """A field of bumps collapses into a single reported defect."""
    sample = syn.make_sample("orange_peel", "medium", seed=1)
    result = inspect_wall(sample.image)
    peel = [item for item in result.defects if item.kind == ORANGE_PEEL]
    assert len(peel) == 1
    assert peel[0].coverage > 0.15


def test_texture_answers_at_a_fine_scale():
    """Micro texture belongs to the small pooling windows."""
    sample = syn.make_sample("orange_peel", "medium", seed=1)
    result = inspect_wall(sample.image)
    assert result.dominant_scale <= 17


def test_texture_has_no_direction():
    """Bumps in every orientation cancel out to a low anisotropy."""
    sample = syn.make_sample("orange_peel", "medium", seed=1)
    result = inspect_wall(sample.image)
    assert result.dominant.metrics["anisotropy"] < 0.42


def test_orange_peel_severity_rises_with_amplitude():
    """A coarser, deeper texture scores higher than a faint one."""
    scores = {}
    for level in ("low", "medium", "high"):
        results = [
            inspect_wall(syn.make_sample("orange_peel", level, seed=seed).image)
            for seed in SEEDS
        ]
        scores[level] = np.median([item.overall_score for item in results])
    assert scores["low"] <= scores["medium"] <= scores["high"]
