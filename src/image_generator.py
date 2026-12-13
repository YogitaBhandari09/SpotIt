
"""Generate a reproducible synthetic fruit dataset for SpotIt."""

import json
from pathlib import Path

import cv2
import numpy as np


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = PROJECT_ROOT / "data" / "generated"
IMAGE_PATH = OUTPUT_DIR / "fruits.png"
ANNOTATION_PATH = OUTPUT_DIR / "annotations.json"

HEIGHT = 900
WIDTH = 1200

RNG = np.random.default_rng(42)

BACKGROUND = (245, 245, 245)

RED = (30, 30, 220)
DARK_RED = (10, 10, 120)
GREEN = (40, 150, 40)

ORANGE = (0, 140, 255)
DARK_ORANGE = (0, 90, 190)

BROWN = (35, 65, 100)


# --------------------------------------------------
# APPLE GENERATOR
# --------------------------------------------------

def draw_apple(image, center, fruit_id, rx, ry):

    x, y = center

    # Apple body
    cv2.ellipse(
        image,
        (x, y),
        (rx, ry),
        0, 0, 360,
        RED,
        -1
    )

    # Apple top indentation
    cv2.ellipse(
        image,
        (x, y - ry + 5),
        (max(5, rx // 4), 7),
        0, 0, 180,
        DARK_RED,
        -1
    )

    # Stem
    cv2.line(
        image,
        (x, y - ry + 3),
        (x + 3, y - ry - 10),
        BROWN,
        4
    )

    # Leaf
    cv2.ellipse(
        image,
        (x + 12, y - ry - 3),
        (10, 5),
        -25, 0, 360,
        GREEN,
        -1
    )

    # Highlight
    cv2.ellipse(
        image,
        (x - rx // 2, y - ry // 3),
        (5, 11),
        20, 0, 360,
        (100, 100, 245),
        -1
    )

    # Bounding box includes the apple, stem and leaf
    bbox = [
        x - rx - 1,
        y - ry - 13,
        x + rx + 2,
        y + ry + 1
    ]

    return {
        "id": fruit_id,
        "class": "apple",
        "bbox": bbox
    }


# --------------------------------------------------
# ORANGE GENERATOR
# --------------------------------------------------

def draw_orange(image, center, fruit_id, rx, ry):

    x, y = center

    # Orange body
    cv2.ellipse(
        image,
        (x, y),
        (rx, ry),
        0, 0, 360,
        ORANGE,
        -1
    )

    # Orange outline
    cv2.ellipse(
        image,
        (x, y),
        (rx, ry),
        0, 0, 360,
        DARK_ORANGE,
        2
    )

    # Orange texture
    texture_points = [
        (-15, -12),
        (12, -20),
        (20, 10),
        (-18, 18),
        (5, 28),
        (25, -5)
    ]

    for dx, dy in texture_points:

        tx = x + dx * rx // 43
        ty = y + dy * ry // 43

        cv2.circle(
            image,
            (tx, ty),
            2,
            (0, 105, 210),
            -1
        )

    # Highlight
    cv2.circle(
        image,
        (x - rx // 3, y - ry // 3),
        7,
        (70, 180, 255),
        -1
    )

    bbox = [
        x - rx - 2,
        y - ry - 2,
        x + rx + 2,
        y + ry + 2
    ]

    return {
        "id": fruit_id,
        "class": "orange",
        "bbox": bbox
    }


# --------------------------------------------------
# DATASET GENERATOR
# --------------------------------------------------

def generate_dataset():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    image = np.full(
        (HEIGHT, WIDTH, 3),
        BACKGROUND,
        dtype=np.uint8
    )

    annotations = []

    fruit_id = 1

    # 5 rows x 10 columns = 50 fruits
    # First 5 columns: apples
    # Last 5 columns: oranges

    for row in range(5):

        for col in range(10):

            # Unique position with small random variation
            x = 65 + col * 118 + int(RNG.integers(-5, 6))
            y = 110 + row * 165 + int(RNG.integers(-8, 9))

            if col < 5:

                # Generate apple with varied dimensions
                rx = int(RNG.integers(34, 49))
                ry = int(RNG.integers(37, 53))

                annotation = draw_apple(
                    image,
                    (x, y),
                    fruit_id,
                    rx,
                    ry
                )

            else:

                # Generate orange with varied dimensions
                rx = int(RNG.integers(35, 49))
                ry = int(RNG.integers(35, 49))

                annotation = draw_orange(
                    image,
                    (x, y),
                    fruit_id,
                    rx,
                    ry
                )

            annotations.append(annotation)

            fruit_id += 1

    # --------------------------------------------------
    # ANNOTATION VALIDATION
    # --------------------------------------------------

    for obj in annotations:

        xmin, ymin, xmax, ymax = obj["bbox"]

        if not (
            0 <= xmin < xmax <= WIDTH
            and 0 <= ymin < ymax <= HEIGHT
        ):
            raise ValueError(
                f"Invalid bounding box: {obj}"
            )

    # --------------------------------------------------
    # SAVE IMAGE
    # --------------------------------------------------

    success = cv2.imwrite(
        str(IMAGE_PATH),
        image
    )

    if not success:
        raise OSError(
            f"Could not save image: {IMAGE_PATH}"
        )

    # --------------------------------------------------
    # SAVE ANNOTATIONS
    # --------------------------------------------------

    dataset = {
        "image": IMAGE_PATH.name,
        "image_width": WIDTH,
        "image_height": HEIGHT,
        "bbox_format": "xmin, ymin, xmax, ymax",
        "coordinate_convention": "xmax and ymax are exclusive",
        "random_seed": 42,
        "objects": annotations
    }

    with ANNOTATION_PATH.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            dataset,
            file,
            indent=2
        )

    # --------------------------------------------------
    # SUMMARY
    # --------------------------------------------------

    apple_count = sum(
        obj["class"] == "apple"
        for obj in annotations
    )

    orange_count = sum(
        obj["class"] == "orange"
        for obj in annotations
    )

    print("\nSPOTIT - SYNTHETIC DATASET")
    print("=" * 55)

    print(f"Total objects: {len(annotations)}")
    print(f"Apples: {apple_count}")
    print(f"Oranges: {orange_count}")

    print(f"\nImage saved: {IMAGE_PATH}")
    print(f"Annotations saved: {ANNOTATION_PATH}")

    print("\nDataset generation completed successfully!")


# --------------------------------------------------
# MAIN
# --------------------------------------------------

if __name__ == "__main__":
    generate_dataset()
