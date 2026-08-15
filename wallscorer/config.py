"""Typed configuration for the inspection pipeline."""

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "default.yaml"


@dataclass(frozen=True)
class NormalizeConfig:
    """Resolution and illumination-flattening settings."""

    long_side: int = 1024
    illumination_scale: int = 65
    min_contrast: float = 0.25
    contrast_scale: int = 17


@dataclass(frozen=True)
class PyramidConfig:
    """Pooling geometries used by the multi-scale pyramid."""

    scales: tuple[int, ...] = (3, 5, 9, 17, 33, 65)
    micro_scales: tuple[int, ...] = (3, 5, 9)
    macro_scales: tuple[int, ...] = (17, 33, 65)
    directional_pairs: tuple[tuple[int, int], ...] = ((1, 9), (1, 15), (3, 31))


@dataclass(frozen=True)
class DetectConfig:
    """Thresholds turning pooled responses into candidate regions."""

    mad_lambda: float = 3.0
    min_amplitude: float = 0.10
    min_component_contrast: float = 0.08
    persistence_floor: float = 0.30
    roughness_reference: float = 0.25
    closing_size: int = 3
    min_area_px: int = 8
    max_defects: int = 40


@dataclass(frozen=True)
class PopulationRule:
    """When repeated anomalies of one size band become a single region."""

    min_scale: int = 3
    max_scale: int = 17
    min_area_fraction: float = 0.0
    max_area_fraction: float = 0.15
    group_radius: int = 17
    min_seeds: int = 14
    min_density: float = 0.3
    min_fill: float = 0.12
    max_anisotropy: float = 0.42
    max_dark_share: float = 0.80
    min_coverage: float = 0.01


def _plaster_defaults():
    """Grouping rule for broad, coarse unevenness."""
    return PopulationRule(
        min_scale=33,
        max_scale=65,
        min_area_fraction=0.001,
        max_area_fraction=0.25,
        group_radius=49,
        min_seeds=4,
        min_density=0.0,
        min_fill=0.12,
        max_anisotropy=0.75,
        max_dark_share=0.80,
        min_coverage=0.03,
    )


@dataclass(frozen=True)
class TextureConfig:
    """The two populations WallScorer groups into regions."""

    orange_peel: PopulationRule = field(default_factory=PopulationRule)
    rough_plaster: PopulationRule = field(default_factory=_plaster_defaults)


@dataclass(frozen=True)
class CrackRule:
    """Geometry a component must show to be called a crack."""

    min_slenderness: float = 8.0
    max_thickness_px: float = 25.0
    min_anisotropy: float = 0.18
    min_persistence: float = 0.30
    max_fill_ratio: float = 0.70
    min_dark_share: float = 0.52
    min_length_px: int = 80
    max_scale: int = 33


@dataclass(frozen=True)
class DustRule:
    """Geometry a component must show to be called dust."""

    max_area_fraction: float = 0.0008
    min_compactness: float = 0.30
    max_persistence: float = 0.55
    max_scale: int = 9


@dataclass(frozen=True)
class RuleConfig:
    """The per-component half of the rule book."""

    crack: CrackRule = field(default_factory=CrackRule)
    dust: DustRule = field(default_factory=DustRule)


@dataclass(frozen=True)
class SeverityWeights:
    """Blend of the four severity terms, plus the coverage full-scale point."""

    strength: float = 0.35
    extent: float = 0.35
    persistence: float = 0.20
    scale: float = 0.10
    extent_reference: float = 0.25


@dataclass(frozen=True)
class SeverityConfig:
    """Severity weights per defect type and the low/medium/high bands."""

    strength_reference: float = 0.25
    low: float = 0.33
    medium: float = 0.66
    default: SeverityWeights = field(default_factory=SeverityWeights)
    crack: SeverityWeights = field(default_factory=SeverityWeights)
    dust: SeverityWeights = field(default_factory=SeverityWeights)
    orange_peel: SeverityWeights = field(default_factory=SeverityWeights)
    rough_plaster: SeverityWeights = field(default_factory=SeverityWeights)

    def weights_for(self, kind):
        """Return the weights registered for a defect type."""
        return getattr(self, kind, self.default)


@dataclass(frozen=True)
class Config:
    """Every knob the pipeline reads."""

    normalize: NormalizeConfig = field(default_factory=NormalizeConfig)
    pyramid: PyramidConfig = field(default_factory=PyramidConfig)
    detect: DetectConfig = field(default_factory=DetectConfig)
    texture: TextureConfig = field(default_factory=TextureConfig)
    rules: RuleConfig = field(default_factory=RuleConfig)
    severity: SeverityConfig = field(default_factory=SeverityConfig)


def _freeze(value):
    """Turn nested lists into tuples so config values stay hashable."""
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    return value


def _build(cls, data):
    """Instantiate a dataclass from a mapping, recursing into nested ones."""
    values = {}
    for spec in dataclasses.fields(cls):
        if spec.name not in data:
            continue
        raw = data[spec.name]
        if dataclasses.is_dataclass(spec.type):
            values[spec.name] = _build(spec.type, raw)
        else:
            values[spec.name] = _freeze(raw)
    return cls(**values)


def load_config(path=None):
    """Load a config file, falling back to the packaged defaults."""
    source = Path(path) if path else DEFAULT_CONFIG_PATH
    if not source.exists():
        return Config()
    data = yaml.safe_load(source.read_text(encoding="utf-8")) or {}
    return _build(Config, data)
