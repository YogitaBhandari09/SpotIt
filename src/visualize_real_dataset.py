
from pathlib import Path
import cv2
import matplotlib.pyplot as plt

IMAGE_DIR = Path("data/input/real_test")
OUTPUT_PATH = Path("outputs/real_image_contact_sheet.jpg")

extensions = {".jpg", ".jpeg", ".png", ".webp"}

images = sorted(
    path for path in IMAGE_DIR.iterdir()
    if path.suffix.lower() in extensions
)

columns = 10
rows = (len(images) + columns - 1) // columns

fig, axes = plt.subplots(rows, columns, figsize=(20, rows * 2.5))
axes = axes.flatten()

for ax, path in zip(axes, images):
    image = cv2.imread(str(path))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    ax.imshow(image)
    ax.set_title(path.name, fontsize=7)
    ax.axis("off")

for ax in axes[len(images):]:
    ax.axis("off")

plt.tight_layout()
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(OUTPUT_PATH, dpi=150)
plt.close()

print("Contact sheet saved:", OUTPUT_PATH)
print("Images inspected:", len(images))
