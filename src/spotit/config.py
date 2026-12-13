"""Configuration for the classical candidate and matching pipeline."""

from dataclasses import dataclass


@dataclass(frozen=True)
class DetectorConfig:
    """Tunable settings. Defaults favour small, CPU-only demonstrations."""

    min_area: int = 250
    saturation_floor: int = 35
    morphology_kernel: int = 5
    match_threshold: float = 0.50
    nms_iou_threshold: float = 0.20
    colour_weight: float = 0.48
    shape_weight: float = 0.27
    texture_weight: float = 0.15
    size_weight: float = 0.10

    def __post_init__(self) -> None:
        if self.min_area < 1 or not 0 <= self.saturation_floor <= 255:
            raise ValueError("min_area must be positive and saturation_floor must be in [0, 255].")
        if not 0 < self.match_threshold <= 1 or not 0 < self.nms_iou_threshold <= 1:
            raise ValueError("Thresholds must be in (0, 1].")
        weights = self.colour_weight + self.shape_weight + self.texture_weight + self.size_weight
        if abs(weights - 1.0) > 1e-6:
            raise ValueError("Similarity weights must sum to 1.0.")
