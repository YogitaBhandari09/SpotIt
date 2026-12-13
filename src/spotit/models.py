"""Small data objects shared by the SpotIt pipeline."""

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class BoundingBox:
    x: int
    y: int
    width: int
    height: int

    @property
    def xyxy(self) -> tuple[int, int, int, int]:
        return self.x, self.y, self.x + self.width, self.y + self.height

    @property
    def area(self) -> int:
        return self.width * self.height

    def as_dict(self) -> dict[str, int]:
        return {"x": self.x, "y": self.y, "width": self.width, "height": self.height}


@dataclass
class Descriptor:
    colour_histogram: np.ndarray
    mean_hsv: tuple[float, float, float]
    circularity: float
    solidity: float
    aspect_ratio: float
    texture_std: float
    relative_area: float

    def summary(self) -> dict[str, Any]:
        return {
            "mean_hsv": [round(value, 3) for value in self.mean_hsv],
            "circularity": round(self.circularity, 4),
            "solidity": round(self.solidity, 4),
            "aspect_ratio": round(self.aspect_ratio, 4),
            "texture_std": round(self.texture_std, 4),
            "relative_area": round(self.relative_area, 6),
        }


@dataclass
class Detection:
    label: str
    box: BoundingBox
    score: float
    score_parts: dict[str, float]
    descriptor: Descriptor

    def as_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "bbox": self.box.as_dict(),
            "score": round(self.score, 4),
            "score_parts": {key: round(value, 4) for key, value in self.score_parts.items()},
            "descriptor": self.descriptor.summary(),
        }


@dataclass
class DetectionResult:
    detections: list[Detection]
    candidate_count: int
    processing_ms: float

    def as_dict(self) -> dict[str, Any]:
        return {"detection_count": len(self.detections), "candidate_count": self.candidate_count,
                "processing_ms": round(self.processing_ms, 2),
                "detections": [item.as_dict() for item in self.detections]}
