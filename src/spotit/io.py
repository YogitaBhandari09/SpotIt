"""Output helpers for reproducible annotated images and machine-readable reports."""

import csv
import io
import json
from pathlib import Path

import cv2
import numpy as np

from .models import DetectionResult


def serialize_csv(result: DetectionResult) -> bytes:
    """Return a compact row-per-detection CSV export."""
    buffer = io.StringIO(newline="")
    fields = ["label", "score", "x", "y", "width", "height"]
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    for detection in result.detections:
        writer.writerow({"label": detection.label, "score": round(detection.score, 4),
                         **detection.box.as_dict()})
    return buffer.getvalue().encode("utf-8")


def save_result(
    image: np.ndarray,
    result: DetectionResult,
    output_image: Path,
    output_report: Path,
    output_original: Path | None = None,
) -> None:
    """Persist the source image, annotation image, and JSON report when requested."""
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
    if output_original is not None:
        output_original.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(output_original), image):
            raise OSError(f"Could not write original image: {output_original}")
    with output_report.open("w", encoding="utf-8") as handle:
        json.dump(result.as_dict(), handle, indent=2)
