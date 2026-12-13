import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = PROJECT_ROOT / "outputs" / "shape_features.csv"

df = pd.read_csv(CSV_PATH)

print("\nSPOTIT - FEATURE ANALYSIS")
print("=" * 60)

features = ["area", "circularity", "aspect_ratio", "solidity"]

for feature in features:
    print(f"\n{feature.upper()}")
    print(df.groupby("class")[feature].agg(["mean", "min", "max"]))

# Visualise circularity against aspect ratio
for fruit in df["class"].unique():
    subset = df[df["class"] == fruit]

    plt.scatter(
        subset["aspect_ratio"],
        subset["circularity"],
        label=fruit,
        s=100
    )

plt.xlabel("Aspect Ratio")
plt.ylabel("Circularity")
plt.title("Apple vs Orange - Shape Feature Comparison")
plt.legend()
plt.grid(True)
plt.show()