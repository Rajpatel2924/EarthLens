
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


# --------------------------------------------------
# 1. Paths and configuration
# --------------------------------------------------

DATA_PATH = Path(
    "datasets/OSCD/processed/model_inputs/paris/"
    "paris_model_dataset.npz"
)

PROBABILITY_PATH = Path(
    "validation_analysis/paris_probability_map.npy"
)

OUTPUT_DIR = Path("validation_analysis")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

THRESHOLD = 0.95


# --------------------------------------------------
# 2. Load data
# --------------------------------------------------

with np.load(DATA_PATH) as data:
    X = data["X"]
    y = data["y"]

probability = np.load(PROBABILITY_PATH)

print("Loaded data:")
print("X shape:", X.shape)
print("Ground truth shape:", y.shape)
print("Probability shape:", probability.shape)


# --------------------------------------------------
# 3. Validate dimensions
# --------------------------------------------------

assert X.shape[0] == 2
assert X.shape[1] == 16
assert X.shape[2:] == y.shape
assert probability.shape == y.shape

print("\nInput validation: PASS")


# --------------------------------------------------
# 4. Generate predictions and error masks
# --------------------------------------------------

prediction = probability >= THRESHOLD

true_positive = prediction & (y == 1)
false_positive = prediction & (y == 0)
false_negative = (~prediction) & (y == 1)

print("\nPixel counts:")
print("True Positives:", int(true_positive.sum()))
print("False Positives:", int(false_positive.sum()))
print("False Negatives:", int(false_negative.sum()))


# --------------------------------------------------
# 5. Create RGB images
# --------------------------------------------------

def create_rgb(image):
    """
    X channels:
    B04 = 3
    B03 = 2
    B02 = 1
    """

    rgb = np.stack(
        [
            image[3],
            image[2],
            image[1]
        ],
        axis=-1
    )

    # Percentile-based contrast stretching
    low = np.percentile(rgb, 2)
    high = np.percentile(rgb, 98)

    rgb = (rgb - low) / (high - low + 1e-8)
    rgb = np.clip(rgb, 0, 1)

    return rgb


earlier_rgb = create_rgb(X[0])
later_rgb = create_rgb(X[1])


# --------------------------------------------------
# 6. Create FP overlay
# --------------------------------------------------

fp_overlay = later_rgb.copy()

# Highlight false positives in red
fp_overlay[false_positive] = [1.0, 0.0, 0.0]


# --------------------------------------------------
# 7. Visualize
# --------------------------------------------------

fig, axes = plt.subplots(2, 2, figsize=(15, 12))

axes[0, 0].imshow(earlier_rgb)
axes[0, 0].set_title("Earlier Satellite Image")

axes[0, 1].imshow(later_rgb)
axes[0, 1].set_title("Later Satellite Image")

axes[1, 0].imshow(false_positive, cmap="gray")
axes[1, 0].set_title("False Positive Mask")

axes[1, 1].imshow(fp_overlay)
axes[1, 1].set_title("False Positives on Later Image")

for ax in axes.flat:
    ax.axis("off")

plt.tight_layout()

output_path = OUTPUT_DIR / "paris_false_positive_inspection.png"

plt.savefig(output_path, dpi=200, bbox_inches="tight")
plt.show()

print("\nVisualization saved:", output_path)


# --------------------------------------------------
# 8. Inspect highest-confidence FP pixels
# --------------------------------------------------

rows, cols = np.where(false_positive)

if len(rows) > 0:

    fp_probabilities = probability[rows, cols]

    order = np.argsort(fp_probabilities)[::-1][:20]

    print("\nTop 20 high-confidence False Positive pixels:")
    print(
        "Rank | Row | Col | Probability | "
        "B02 Diff | B03 Diff | B04 Diff | B08 Diff | B11 Diff"
    )

    for rank, idx in enumerate(order, start=1):

        r = rows[idx]
        c = cols[idx]

        band_diffs = np.abs(X[1, :, r, c] - X[0, :, r, c])

        print(
            f"{rank:4d} | {r:3d} | {c:3d} | "
            f"{probability[r, c]:.4f} | "
            f"{band_diffs[1]:.4f} | "
            f"{band_diffs[2]:.4f} | "
            f"{band_diffs[3]:.4f} | "
            f"{band_diffs[7]:.4f} | "
            f"{band_diffs[11]:.4f}"
        )

else:
    print("\nNo False Positive pixels found at this threshold.")

print("\nFalse Positive inspection completed.")
