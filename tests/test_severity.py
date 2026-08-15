"""Severity scoring, bands and the explanations that go with them."""

import pytest

from wallscorer.classify import CRACK, DUST
from wallscorer.config import load_config
from wallscorer.severity import (
    HIGH,
    LOW,
    MEDIUM,
    severity_band,
    severity_score,
    severity_terms,
)


def _metrics(**overrides):
    """A complete metric table with sensible neutral values."""
    base = {
        "strength": 0.1,
        "persistence": 0.2,
        "scale_fraction": 0.1,
        "area_fraction": 0.01,
        "length_fraction": 0.01,
    }
    base.update(overrides)
    return base


@pytest.fixture(name="severity")
def fixture_severity():
    """The packaged severity settings."""
    return load_config().severity


def test_bands_split_the_score_range(severity):
    """Low, medium and high partition [0, 1]."""
    assert severity_band(0.10, severity) == LOW
    assert severity_band(0.50, severity) == MEDIUM
    assert severity_band(0.90, severity) == HIGH


def test_score_rises_with_every_term(severity):
    """Each of the four terms can only push the score up."""
    quiet = severity_score(DUST, _metrics(), severity)
    for term in ("strength", "persistence", "scale_fraction", "area_fraction"):
        louder = severity_score(DUST, _metrics(**{term: 0.9}), severity)
        assert louder >= quiet


def test_score_stays_inside_the_unit_range(severity):
    """Even an extreme defect cannot exceed one."""
    loud = _metrics(
        strength=9.0,
        persistence=1.0,
        scale_fraction=1.0,
        area_fraction=1.0,
        length_fraction=1.0,
    )
    assert 0.0 <= severity_score(CRACK, loud, severity) <= 1.0


def test_a_black_speck_is_not_severe(severity):
    """Huge contrast over a handful of pixels stays low."""
    speck = _metrics(strength=1.0, area_fraction=0.00005, persistence=0.17)
    assert severity_band(severity_score(DUST, speck, severity), severity) == LOW


def test_a_crack_is_scored_by_reach_not_area(severity):
    """A hairline crack crossing the wall covers no area but is serious."""
    hairline = _metrics(
        strength=0.4, area_fraction=0.004, length_fraction=0.8, persistence=0.5
    )
    terms = severity_terms(CRACK, hairline, severity)
    assert terms["extent"] > 0.9
    assert severity_score(CRACK, hairline, severity) > 0.4


def test_the_same_defect_scores_differently_by_type(severity):
    """Weights are registered per defect type, so the verdicts differ."""
    shared = _metrics(strength=0.3, area_fraction=0.05, persistence=0.4)
    assert severity_score(DUST, shared, severity) != severity_score(
        "rough_plaster", shared, severity
    )


def test_unknown_types_fall_back_to_the_default_weights(severity):
    """An unnamed region still receives a score."""
    assert 0.0 <= severity_score("unknown", _metrics(), severity) <= 1.0
