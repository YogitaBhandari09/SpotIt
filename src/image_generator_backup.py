"""Create the deterministic synthetic image used by the SpotIt examples."""

import json
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "data" / "generated"
IMAGE_PATH = OUTPUT_DIR / "fruits.png"
ANNOTATION_PATH = OUTPUT_DIR / "annotations.json"
HEIGHT, WIDTH = 600, 900
RED, DARK_RED, GREEN = (30, 30, 220), (10, 10, 120), (40, 150, 40)
ORANGE, DARK_ORANGE, BROWN = (0, 140, 255), (0, 90, 190), (35, 65, 100)


def draw_apple(image: np.ndarray, center: tuple[int, int], fruit_id: int) -> dict:
    x, y = center
    cv2.ellipse(image, (x, y), (42, 45), 0, 0, 360, RED, -1)
    cv2.ellipse(image, (x, y - 40), (12, 7), 0, 0, 180, DARK_RED, -1)
    cv2.line(image, (x, y - 42), (x + 3, y - 55), BROWN, 5)
    cv2.ellipse(image, (x + 12, y - 48), (10, 5), -25, 0, 360, GREEN, -1)
    cv2.ellipse(image, (x - 18, y - 15), (5, 11), 20, 0, 360, (100, 100, 245), -1)
    return {"id": fruit_id, "class": "apple", "bbox": [x - 43, y - 56, x + 44, y + 47]}


def draw_orange(image: np.ndarray, center: tuple[int, int], fruit_id: int) -> dict:
    x, y = center
    cv2.circle(image, (x, y), 43, ORANGE, -1)
    cv2.circle(image, (x, y), 43, DARK_ORANGE, 2)
    for dx, dy in [(-15, -12), (12, -20), (20, 10), (-18, 18), (5, 28), (25, -5)]:
        cv2.circle(image, (x + dx, y + dy), 2, (0, 105, 210), -1)
    cv2.circle(image, (x - 15, y - 15), 7, (70, 180, 255), -1)
    return {"id": fruit_id, "class": "orange", "bbox": [x - 44, y - 44, x + 45, y + 45]}


def generate_dataset() -> tuple[Path, Path]:
    """Generate the image and matching exclusive-coordinate annotations."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    image = np.full((HEIGHT, WIDTH, 3), 245, dtype=np.uint8)
    annotations: list[dict] = []
    for fruit_id, x in enumerate([100, 275, 450, 625, 800], start=1):
        annotations.append(draw_apple(image, (x, 165), fruit_id))
    for fruit_id, x in enumerate([100, 275, 450, 625, 800], start=6):
        annotations.append(draw_orange(image, (x, 435), fruit_id))
    if not cv2.imwrite(str(IMAGE_PATH), image):
        raise OSError(f"Could not write image: {IMAGE_PATH}")
    with ANNOTATION_PATH.open("w", encoding="utf-8") as file:
        json.dump({"image": IMAGE_PATH.name, "image_width": WIDTH, "image_height": HEIGHT,
                   "bbox_format": "xmin, ymin, xmax, ymax", "coordinate_convention": "xmax and ymax are exclusive",
                   "objects": annotations}, file, indent=2)
    print(f"Generated {len(annotations)} objects: {IMAGE_PATH}")
    return IMAGE_PATH, ANNOTATION_PATH


if __name__ == "__main__":
    generate_dataset()
