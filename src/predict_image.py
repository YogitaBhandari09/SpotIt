
import cv2
import joblib
import numpy as np

from pathlib import Path


MODEL_PATH = Path("outputs/spotit_classifier.joblib")
IMAGE_PATH = Path("data/generated/test_fruits.png")
OUTPUT_PATH = Path("outputs/test_prediction_result.png")


def extract_features(contour):
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)

    if area == 0 or perimeter == 0:
        return None

    x, y, w, h = cv2.boundingRect(contour)

    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)

    circularity = (4 * np.pi * area) / (perimeter ** 2)
    aspect_ratio = w / h if h else 0
    solidity = area / hull_area if hull_area else 0

    return [[
        area,
        perimeter,
        circularity,
        aspect_ratio,
        solidity
    ]]


def main():

    if not MODEL_PATH.exists():
        raise FileNotFoundError("Trained model not found.")

    if not IMAGE_PATH.exists():
        raise FileNotFoundError("Input image not found.")

    model = joblib.load(MODEL_PATH)

    image = cv2.imread(str(IMAGE_PATH))
    result = image.copy()

    # General foreground segmentation.
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1]

    _, mask = cv2.threshold(
        saturation, 40, 255, cv2.THRESH_BINARY
    )

    kernel = np.ones((3, 3), np.uint8)

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    detection_count = 0

    for contour in contours:

        if cv2.contourArea(contour) < 100:
            continue

        features = extract_features(contour)

        if features is None:
            continue

        prediction = model.predict(features)[0]
        probabilities = model.predict_proba(features)[0]

        confidence = max(probabilities)

        x, y, w, h = cv2.boundingRect(contour)

        color = (0, 255, 0)

        cv2.rectangle(
            result,
            (x, y),
            (x + w, y + h),
            color,
            2
        )

        label = f"{prediction}: {confidence:.2f}"

        cv2.putText(
            result,
            label,
            (x, max(y - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2
        )

        detection_count += 1

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    cv2.imwrite(str(OUTPUT_PATH), result)

    print("\nSPOTIT - IMAGE PREDICTION")
    print("=" * 50)
    print("Contours detected:", len(contours))
    print("Fruit predictions:", detection_count)
    print("Output saved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
