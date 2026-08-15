"""Crack detection on generated fractures with known masks."""

import numpy as np
import pytest

from wallscorer import synthetic as syn
from wallscorer.classify import CRACK
from wallscorer.images import resize_mask
from wallscorer.pipeline import inspect_wall

SEEDS = (1, 2, 3)


def _iou(predicted, truth):
    """Pixel agreement between a prediction and the ground truth."""
    fitted = resize_mask(truth, predicted.shape)
    union = (predicted | fitted).sum()
    return float((predicted & fitted).sum()) / float(union or 1)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("level", ["medium", "high"])
def test_crack_is_named_correctly(level, seed):
    """A generated fracture is reported as a crack."""
    sample = syn.make_sample("crack", level, seed=seed)
    result = inspect_wall(sample.image)
    assert result.surface == CRACK


@pytest.mark.parametrize("seed", SEEDS)
def test_crack_mask_lands_on_the_crack(seed):
    """The reported region overlaps the fracture that was drawn."""
    sample = syn.make_sample("crack", "medium", seed=seed)
    result = inspect_wall(sample.image)
    assert _iou(result.type_map > 0, sample.mask) > 0.35


def test_crack_covers_little_of_the_wall():
    """A crack is a thin structure, not a region."""
    sample = syn.make_sample("crack", "medium", seed=1)
    result = inspect_wall(sample.image)
    assert result.affected_fraction < 0.10


def test_crack_is_dark_and_directional():
    """The evidence behind the verdict says what a crack looks like."""
    sample = syn.make_sample("crack", "high", seed=1)
    result = inspect_wall(sample.image)
    metrics = result.dominant.metrics
    assert metrics["dark_share"] > 0.5
    assert metrics["anisotropy"] > 0.18
    assert metrics["slenderness"] > 8.0


def test_crack_severity_rises_with_depth():
    """A deeper, wider fracture scores higher than a faint one."""
    scores = {}
    for level in ("low", "medium", "high"):
        results = [
            inspect_wall(syn.make_sample("crack", level, seed=seed).image)
            for seed in SEEDS
        ]
        scores[level] = np.median([item.overall_score for item in results])
    assert scores["low"] < scores["medium"] <= scores["high"]


def test_a_crack_is_not_called_a_texture():
    """Dark line structures never fall through to the texture rules."""
    sample = syn.make_sample("crack", "high", seed=3)
    result = inspect_wall(sample.image)
    assert result.surface != "orange_peel"
