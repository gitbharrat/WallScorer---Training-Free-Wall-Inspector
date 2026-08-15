"""Severity scoring.

A large pooling response is not the same thing as a serious defect: a
pitch-black two-pixel speck answers as strongly as a structural crack.
Severity therefore blends four terms -- response strength, how much wall the
defect claims, how many scales it survives and how coarse it is -- with
weights registered per defect type, so the speck stays low and the crack
does not.
"""

from wallscorer.classify import CRACK
from wallscorer.stats import saturate

LOW = "low"
MEDIUM = "medium"
HIGH = "high"
BANDS = (LOW, MEDIUM, HIGH)


def extent_term(kind, metrics, weights):
    """How much wall the defect claims.

    Cracks are measured by reach rather than by area: a hairline crack that
    crosses a whole wall covers almost no pixels but is not a small defect.
    """
    key = "length_fraction" if kind == CRACK else "area_fraction"
    return saturate(metrics[key], weights.extent_reference)


def severity_terms(kind, metrics, config):
    """The four normalized terms behind a severity score."""
    weights = config.weights_for(kind)
    return {
        "strength": saturate(metrics["strength"], config.strength_reference),
        "extent": extent_term(kind, metrics, weights),
        "persistence": min(float(metrics["persistence"]), 1.0),
        "scale": min(float(metrics["scale_fraction"]), 1.0),
    }


def severity_score(kind, metrics, config):
    """Blend the terms with the weights registered for this defect type."""
    weights = config.weights_for(kind)
    terms = severity_terms(kind, metrics, config)
    blend = (
        weights.strength * terms["strength"]
        + weights.extent * terms["extent"]
        + weights.persistence * terms["persistence"]
        + weights.scale * terms["scale"]
    )
    total = weights.strength + weights.extent + weights.persistence + weights.scale
    if total <= 0.0:
        return 0.0
    return float(min(blend / total, 1.0))


def severity_band(score, config):
    """Map a continuous score onto low / medium / high."""
    if score < config.low:
        return LOW
    if score < config.medium:
        return MEDIUM
    return HIGH
