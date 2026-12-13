"""Output helpers for reproducible annotated images and machine-readable reports."""

import json
from pathlib import Path

import cv2
import numpy as np

from .models import DetectionResult


def save_result(image: np.ndarray, result: DetectionResult, output_image: Path, output_report: Path) -> None:
    output_image.parent.mkdir(parents=True, exist_ok=True)
    output_report.parent.mkdir(parents=True, exist_ok=True)
    canvas = image.copy()
    for item in result.detections:
        box = item.box
        cv2.rectangle(canvas, (box.x, box.y), (box.x + box.width - 1, box.y + box.height - 1), (0, 190, 0), 2)
        label = f"{item.label} {item.score:.2f}"
        cv2.putText(canvas, label, (box.x, max(18, box.y - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 80, 0), 2, cv2.LINE_AA)
    if not cv2.imwrite(str(output_image), canvas):
        raise OSError(f"Could not write annotated image: {output_image}")
    with output_report.open("w", encoding="utf-8") as handle:
        json.dump(result.as_dict(), handle, indent=2)
