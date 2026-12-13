
from pathlib import Path

IMAGE_DIR = Path("data/input/real_test")

extensions = {".jpg", ".jpeg", ".png", ".webp"}

images = [
    path for path in IMAGE_DIR.iterdir()
    if path.suffix.lower() in extensions
]

print("\nSPOTIT - REAL IMAGE INSPECTION")
print("=" * 45)
print("Total images:", len(images))

for image in images:
    print(image.name)
