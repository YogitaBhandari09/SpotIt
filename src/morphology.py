
import cv2
import numpy as np
from pathlib import Path

# Load image
PROJECT_ROOT = Path(__file__).resolve().parents[1]

IMAGE_PATH = PROJECT_ROOT / "data" / "generated" / "fruits.png"

image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise FileNotFoundError("Image not found!")

# Convert to HSV
hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

# Create apple mask
lower_red = np.array([0, 100, 80])
upper_red = np.array([10, 255, 255])

mask = cv2.inRange(hsv, lower_red, upper_red)

# Create morphological kernel
kernel = np.ones((5, 5), np.uint8)

# Apply operations
erosion = cv2.erode(mask, kernel, iterations=1)

dilation = cv2.dilate(mask, kernel, iterations=1)

opening = cv2.morphologyEx(
    mask,
    cv2.MORPH_OPEN,
    kernel
)

closing = cv2.morphologyEx(
    mask,
    cv2.MORPH_CLOSE,
    kernel
)

# Display results
cv2.imshow("Original Mask", mask)
cv2.imshow("Erosion", erosion)
cv2.imshow("Dilation", dilation)
cv2.imshow("Opening", opening)
cv2.imshow("Closing", closing)

cv2.waitKey(0)
cv2.destroyAllWindows()
