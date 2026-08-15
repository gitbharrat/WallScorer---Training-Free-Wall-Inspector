"""WallScorer: a training-free wall surface inspector built on max pooling."""

from wallscorer.config import Config, load_config
from wallscorer.pipeline import (
    Defect,
    InspectionResult,
    inspect_file,
    inspect_wall,
)

__version__ = "0.1.0"

__all__ = [
    "Config",
    "Defect",
    "InspectionResult",
    "inspect_file",
    "inspect_wall",
    "load_config",
]
