"""SpotIt: transparent, training-free instance detection with classical CV."""

from .config import DetectorConfig
from .detector import MultiClassReferenceDetector, ReferenceDetector

__all__ = ["DetectorConfig", "ReferenceDetector", "MultiClassReferenceDetector"]
