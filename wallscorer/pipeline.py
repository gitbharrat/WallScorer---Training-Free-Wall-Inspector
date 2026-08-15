"""The public inspection pipeline."""

from collections import Counter
from dataclasses import dataclass

import numpy as np

from wallscorer.candidates import anomaly_mask
from wallscorer.classify import (
    KIND_INDEX,
    ORANGE_PEEL,
    ROUGH_PLASTER,
    UNKNOWN,
    classify,
    population_evidence,
)
from wallscorer.components import Component, extract_components
from wallscorer.config import load_config
from wallscorer.explain import CLEAN, format_summary
from wallscorer.features import WallFeatures, extract_features, roughness_map
from wallscorer.images import load_image, load_mask, prepare
from wallscorer.severity import BANDS, severity_band, severity_score
from wallscorer.stats import EPS
from wallscorer.texture import population_regions

POPULATION_KINDS = (ORANGE_PEEL, ROUGH_PLASTER)


def _rounded(mapping, digits=4):
    """Round every value of a numeric mapping for reporting."""
    return {key: round(float(value), digits) for key, value in mapping.items()}


@dataclass(frozen=True)
class Defect:
    """One reported defect: what it is, how bad it is, and why."""

    kind: str
    severity: str
    score: float
    evidence: dict
    component: Component

    @property
    def metrics(self):
        """The component measurements behind the verdict."""
        return self.component.metrics

    @property
    def coverage(self):
        """Fraction of the wall this defect covers."""
        return self.component["area_fraction"]

    @property
    def dominant_scale(self):
        """Pooling window that answers strongest here."""
        return int(self.component["dominant_scale"])

    @property
    def bbox(self):
        """Bounding box as ``(top, left, bottom, right)``."""
        return self.component.bbox

    def mask(self, shape):
        """Full-frame boolean mask of this defect."""
        return self.component.mask(shape)

    def to_dict(self):
        """JSON-friendly view of the defect."""
        return {
            "type": self.kind,
            "severity": self.severity,
            "score": round(self.score, 4),
            "coverage": round(self.coverage, 5),
            "dominant_scale": self.dominant_scale,
            "bbox": list(self.bbox),
            "area_px": self.component.area,
            "evidence": _rounded(self.evidence),
            "metrics": _rounded(self.metrics),
        }


@dataclass(frozen=True)
class InspectionResult:
    """Everything the inspector concluded about one photograph."""

    defects: list
    dominant: Defect | None
    features: WallFeatures
    roughness: np.ndarray
    type_map: np.ndarray
    severity_map: np.ndarray
    counts: dict
    overall_roughness: float
    overall_score: float
    overall_severity: str
    surface: str
    hidden: int

    @property
    def shape(self):
        """Height and width of the analysed frame."""
        return self.features.shape

    @property
    def affected_fraction(self):
        """Share of the wall claimed by any defect."""
        return float((self.type_map > 0).sum()) / max(self.features.wall_area, 1)

    @property
    def dominant_scale(self):
        """Feature size of the headline defect, in pixels."""
        return self.dominant.dominant_scale if self.dominant else 0

    @property
    def relief(self):
        """How much of the wall's structure is coarse rather than fine.

        Zero is a surface whose structure is all fine texture, one is a
        surface that is all broad undulation.  It separates a sanded wall
        that needs another coat from one that needs filling.
        """
        wall = self.features.mask
        fine = float(self.features.micro[wall].sum())
        coarse = float(self.features.macro[wall].sum())
        return coarse / (fine + coarse + EPS)

    def mask_of(self, kind):
        """Boolean mask of every pixel assigned to one defect type."""
        return self.type_map == KIND_INDEX.get(kind, 0)

    def summary(self):
        """The printable headline block."""
        return format_summary(self)

    def to_dict(self):
        """JSON-friendly view of the whole result."""
        return {
            "surface": self.surface,
            "overall_roughness": round(self.overall_roughness, 4),
            "overall_severity": self.overall_severity,
            "overall_score": round(self.overall_score, 4),
            "relief": round(self.relief, 4),
            "affected_fraction": round(self.affected_fraction, 5),
            "dominant_scale": self.dominant_scale,
            "counts": dict(self.counts),
            "hidden_defects": self.hidden,
            "defects": [defect.to_dict() for defect in self.defects],
        }


def _score_defect(kind, component, evidence, config):
    """Attach a severity verdict to a classified component."""
    score = severity_score(kind, component.metrics, config.severity)
    return Defect(kind, severity_band(score, config.severity), score, evidence,
                  component)


def _population_defects(components, features, config):
    """Grouped regions of repeated anomalies, and what they absorbed."""
    defects, absorbed = [], set()
    for kind in POPULATION_KINDS:
        rule = getattr(config.texture, kind)
        regions, taken = population_regions(components, features, rule)
        for region in regions:
            evidence = population_evidence(region.metrics, rule)
            defects.append(_score_defect(kind, region, evidence, config))
        absorbed |= taken
    return defects, absorbed


def _component_defects(components, absorbed, config):
    """Classify and score every component the grouping pass left alone."""
    defects = []
    for component in components:
        if component.index in absorbed:
            continue
        kind, evidence = classify(component, config)
        defects.append(_score_defect(kind, component, evidence, config))
    return defects


def _visible_components(features, config):
    """Anomalies large enough and strong enough to be worth reporting."""
    candidates = anomaly_mask(features, config.detect)
    found = extract_components(candidates, features, config.detect.min_area_px)
    floor = config.detect.min_component_contrast
    return [item for item in found if item["strength"] >= floor]


def find_defects(features, config):
    """Detect, group, classify and score every anomaly on the wall."""
    components = _visible_components(features, config)
    grouped, absorbed = _population_defects(components, features, config)
    defects = grouped + _component_defects(components, absorbed, config)
    return sorted(defects, key=lambda defect: defect.score, reverse=True)


def _painting_order(defect):
    """Broad regions first, so smaller and more specific defects stay visible.

    A crack usually runs straight through a patch of texture.  Painting by
    severity alone would let the larger region bury it, so area decides the
    order and severity only breaks ties.
    """
    return -defect.component.area, defect.score


def paint_maps(defects, features):
    """Per-pixel defect type and severity band, specific defects on top."""
    type_map = np.zeros(features.shape, dtype=np.uint8)
    severity_map = np.zeros(features.shape, dtype=np.uint8)
    for defect in sorted(defects, key=_painting_order):
        window = defect.component.window
        local = defect.component.local_mask & features.mask[window]
        type_map[window][local] = KIND_INDEX[defect.kind]
        severity_map[window][local] = BANDS.index(defect.severity) + 1
    return type_map, severity_map


def _headline(defects, roughness, features, config):
    """Pick the defect that speaks for the wall and score the wall itself."""
    named = [defect for defect in defects if defect.kind != UNKNOWN]
    dominant = named[0] if named else (defects[0] if defects else None)
    wall = roughness[features.mask]
    base = float(wall.mean()) if wall.size else 0.0
    score = max([base] + [defect.score for defect in named])
    surface = dominant.kind if dominant else CLEAN
    return dominant, surface, base, score, severity_band(score, config.severity)


def inspect_wall(image, wall_mask=None, config=None):
    """Inspect a wall photograph and return defects, scores and evidence."""
    settings = config or load_config()
    rgb, mask = prepare(image, wall_mask, settings.normalize.long_side)
    features = extract_features(rgb, mask, settings)
    return _assemble(features, find_defects(features, settings), settings)


def _assemble(features, found, settings):
    """Turn the raw defect list into the reported result."""
    roughness = roughness_map(features, settings.detect)
    type_map, severity_map = paint_maps(found, features)
    dominant, surface, base, score, band = _headline(
        found, roughness, features, settings
    )
    kept = found[: settings.detect.max_defects]
    return InspectionResult(
        defects=kept,
        dominant=dominant,
        features=features,
        roughness=roughness,
        type_map=type_map,
        severity_map=severity_map,
        counts=dict(Counter(defect.kind for defect in found)),
        overall_roughness=base,
        overall_score=score,
        overall_severity=band,
        surface=surface,
        hidden=len(found) - len(kept),
    )


def inspect_file(path, mask_path=None, config=None):
    """Inspect an image on disk, with an optional wall-mask image."""
    image = load_image(path)
    mask = load_mask(mask_path, image.shape) if mask_path else None
    return inspect_wall(image, mask, config)
