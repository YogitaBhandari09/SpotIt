"""Export HSV masks for the generated fruit image without requiring a GUI."""

from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def create_masks(image_path: Path = PROJECT_ROOT / "data" / "generated" / "fruits.png") -> dict[str, Path]:
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Image not found: {image_path}")
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    output_dir = PROJECT_ROOT / "outputs"
    output_dir.mkdir(exist_ok=True)
    ranges = {"red": (np.array([0, 100, 80]), np.array([10, 255, 255])), "orange": (np.array([11, 100, 80]), np.array([25, 255, 255]))}
    paths = {}
    for name, (lower, upper) in ranges.items():
        path = output_dir / f"{name}_mask.png"
        if not cv2.imwrite(str(path), cv2.inRange(hsv, lower, upper)):
            raise OSError(f"Could not write mask: {path}")
        paths[name] = path
    return paths


if __name__ == "__main__":
    create_masks()
