"""Render ground-truth boxes to an image file without requiring a GUI."""

import json
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def render_annotations() -> Path:
    image_path = PROJECT_ROOT / "data" / "generated" / "fruits.png"
    annotation_path = PROJECT_ROOT / "data" / "generated" / "annotations.json"
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Could not load image: {image_path}")
    with annotation_path.open(encoding="utf-8") as file:
        objects = json.load(file)["objects"]
    for obj in objects:
        xmin, ymin, xmax, ymax = obj["bbox"]
        colour = (0, 255, 0) if obj["class"] == "apple" else (255, 0, 0)
        cv2.rectangle(image, (xmin, ymin), (xmax - 1, ymax - 1), colour, 2)
        cv2.putText(image, obj["class"], (xmin, max(15, ymin - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 2)
    output_path = PROJECT_ROOT / "outputs" / "annotations.png"
    output_path.parent.mkdir(exist_ok=True)
    if not cv2.imwrite(str(output_path), image):
        raise OSError(f"Could not write annotation image: {output_path}")
    return output_path


if __name__ == "__main__":
    print(render_annotations())
