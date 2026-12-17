
import os
import numpy as np
import matplotlib.pyplot as plt


# --------------------------------------------------
# 1. Paths
# --------------------------------------------------

DATA_PATH = (
    "datasets/OSCD/processed/model_inputs/"
    "paris/paris_model_dataset.npz"
)

PROBABILITY_PATH = (
    "validation_analysis/paris_probability_map.npy"
)

OUTPUT_PATH = (
    "validation_analysis/paris_prediction_comparison.png"
)


# --------------------------------------------------
# 2. Load data
# --------------------------------------------------

print("Loading Paris satellite images...")

with np.load(DATA_PATH) as data:
    X = data["X"]
    y = data["y"]

probability_map = np.load(PROBABILITY_PATH)

assert probability_map.shape == y.shape
assert X.shape[1] >= 13

print("Satellite input shape:", X.shape)
print("Reference mask shape:", y.shape)
print("Probability map shape:", probability_map.shape)


# --------------------------------------------------
# 3. Create RGB images
# --------------------------------------------------

# Channel order:
# B02 = 1, B03 = 2, B04 = 3
# RGB display order = B04, B03, B02

date1_rgb = np.stack(
    [X[0, 3], X[0, 2], X[0, 1]],
    axis=-1
)

date2_rgb = np.stack(
    [X[1, 3], X[1, 2], X[1, 1]],
    axis=-1
)

date1_rgb = np.clip(date1_rgb, 0, 1)
date2_rgb = np.clip(date2_rgb, 0, 1)


# --------------------------------------------------
# 4. Generate binary predictions
# --------------------------------------------------

prediction_50 = (
    probability_map >= 0.50
).astype(np.uint8)

prediction_95 = (
    probability_map >= 0.95
).astype(np.uint8)

print("\nActual changed pixels:", int(y.sum()))
print("Prediction at 0.50:", int(prediction_50.sum()))
print("Prediction at 0.95:", int(prediction_95.sum()))


# --------------------------------------------------
# 5. Plot comparison
# --------------------------------------------------

fig, axes = plt.subplots(
    2, 3,
    figsize=(18, 11)
)

fig.suptitle(
    "EarthLens - Paris Change Detection Results",
    fontsize=17,
    fontweight="bold"
)

# Earlier satellite image
axes[0, 0].imshow(date1_rgb)
axes[0, 0].set_title("Date 1 - Earlier Image")

# Later satellite image
axes[0, 1].imshow(date2_rgb)
axes[0, 1].set_title("Date 2 - Later Image")

# Actual reference mask
axes[0, 2].imshow(y, cmap="gray", vmin=0, vmax=1)
axes[0, 2].set_title("Ground Truth - Actual Changes")

# Model prediction 0.50
axes[1, 0].imshow(
    prediction_50,
    cmap="gray",
    vmin=0,
    vmax=1
)
axes[1, 0].set_title(
    f"Model Prediction - Threshold 0.50 "
    f"({prediction_50.sum()} pixels)"
)

# Model prediction 0.95
axes[1, 1].imshow(
    prediction_95,
    cmap="gray",
    vmin=0,
    vmax=1
)
axes[1, 1].set_title(
    f"Model Prediction - Threshold 0.95 "
    f"({prediction_95.sum()} pixels)"
)

# Probability map
image = axes[1, 2].imshow(
    probability_map,
    cmap="inferno",
    vmin=0,
    vmax=1
)

axes[1, 2].set_title("Model Change Probability Map")

fig.colorbar(
    image,
    ax=axes[1, 2],
    fraction=0.046,
    pad=0.04
)

for ax in axes.flat:
    ax.axis("off")

plt.tight_layout(rect=[0, 0, 1, 0.95])

os.makedirs(
    os.path.dirname(OUTPUT_PATH),
    exist_ok=True
)

plt.savefig(
    OUTPUT_PATH,
    dpi=200,
    bbox_inches="tight"
)

print("\nVisualization saved:", OUTPUT_PATH)

plt.show()
