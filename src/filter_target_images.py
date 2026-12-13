
from pathlib import Path

IMAGE_DIR = Path("data/input/real_test")

targets = ["apple", "orange"]
extensions = {".jpg", ".jpeg", ".png", ".webp"}

selected = [
    path for path in IMAGE_DIR.iterdir()
    if path.suffix.lower() in extensions
    and any(target in path.stem.lower() for target in targets)
]

selected.sort()

print("\nSPOTIT - TARGET IMAGE SELECTION")
print("=" * 45)
print("Selected images:", len(selected))

for path in selected:
    print(path.name)

print("\nClass distribution:")
for target in targets:
    count = sum(target in path.stem.lower() for path in selected)
    print(f"{target.title()}: {count}")
