
import cv2
import json
import random
import numpy as np

from pathlib import Path


WIDTH = 1200
HEIGHT = 900

OUTPUT_DIR = Path("data/generated")

IMAGE_PATH = OUTPUT_DIR / "test_fruits.png"
ANNOTATION_PATH = OUTPUT_DIR / "test_annotations.json"

random.seed(2026)
rng = np.random.default_rng(2026)


def draw_apple(image, cx, cy, w, h):
    x = cx - w // 2
    y = cy - h // 2

    # Apple body
    cv2.ellipse(
        image,
        (cx, cy),
        (w // 2, h // 2),
        random.randint(-8, 8),
        0, 360,
        (30, 30, 210),
        -1
    )

    # Apple top indentation
    cv2.ellipse(
        image,
        (cx, y + 5),
        (w // 5, 7),
        0, 0, 180,
        (20, 20, 150),
        -1
    )

    # Stem
    cv2.line(
        image,
        (cx, y + 7),
        (cx + 3, y - 9),
        (35, 65, 45),
        4
    )

    # Leaf
    cv2.ellipse(
        image,
        (cx + 10, y - 5),
        (10, 5),
        -25,
        0, 360,
        (35, 130, 40),
        -1
    )

    # Highlight
    cv2.ellipse(
        image,
        (cx - 15, cy - 12),
        (6, 13),
        20,
        0, 360,
        (100, 100, 230),
        -1
    )

    return [
        x - 12,
        y - 12,
        x + w + 12,
        y + h
    ]


def draw_orange(image, cx, cy, w, h):
    x = cx - w // 2
    y = cy - h // 2

    # Orange body
    cv2.ellipse(
        image,
        (cx, cy),
        (w // 2, h // 2),
        random.randint(-8, 8),
        0, 360,
        (0, 145, 255),
        -1
    )

    # Orange texture
    for _ in range(25):
        px = random.randint(x + 8, x + w - 8)
        py = random.randint(y + 8, y + h - 8)

        if ((px - cx) / (w / 2)) ** 2 + \
           ((py - cy) / (h / 2)) ** 2 <= 0.75:

            cv2.circle(
                image,
                (px, py),
                2,
                (0, 120, 220),
                -1
            )

    # Highlight
    cv2.ellipse(
        image,
        (cx - 15, cy - 12),
        (6, 12),
        20,
        0, 360,
        (50, 180, 255),
        -1
    )

    return [x, y, x + w, y + h]


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    image = np.full(
        (HEIGHT, WIDTH, 3),
        245,
        dtype=np.uint8
    )

    # Create 25 apples and 25 oranges.
    labels = ["apple"] * 25 + ["orange"] * 25
    random.shuffle(labels)

    # Randomize positions using shuffled grid cells.
    positions = [
        (col, row)
        for row in range(5)
        for col in range(10)
    ]

    random.shuffle(positions)

    annotations = []

    for index, (label, (col, row)) in enumerate(
        zip(labels, positions), start=1
    ):

        cx = col * 120 + 60 + random.randint(-8, 8)
        cy = row * 180 + 90 + random.randint(-8, 8)

        w = random.randint(72, 100)
        h = random.randint(80, 112)

        if label == "apple":
            bbox = draw_apple(image, cx, cy, w, h)
        else:
            bbox = draw_orange(image, cx, cy, w, h)

        annotations.append({
            "id": index,
            "class": label,
            "bbox": bbox
        })

    cv2.imwrite(str(IMAGE_PATH), image)

    annotation_data = {
        "image": IMAGE_PATH.name,
        "image_width": WIDTH,
        "image_height": HEIGHT,
        "bbox_format": "xyxy",
        "coordinate_convention": "xmax_ymax_exclusive",
        "random_seed": 2026,
        "objects": annotations
    }

    with open(ANNOTATION_PATH, "w") as file:
        json.dump(annotation_data, file, indent=4)

    print("\nSPOTIT - TEST IMAGE GENERATION")
    print("=" * 50)
    print("Total objects:", len(annotations))
    print("Apples:", sum(a["class"] == "apple" for a in annotations))
    print("Oranges:", sum(a["class"] == "orange" for a in annotations))
    print("Image saved:", IMAGE_PATH)
    print("Annotations saved:", ANNOTATION_PATH)


if __name__ == "__main__":
    main()
