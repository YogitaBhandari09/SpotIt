"""SpotIt: transparent, training-free instance detection with classical CV."""

from .config import DetectorConfig
from .detector import ReferenceDetector

__all__ = ["DetectorConfig", "ReferenceDetector"]
