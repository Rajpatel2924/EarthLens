
import numpy as np
import matplotlib.pyplot as plt
import os

DATA_PATH = (
    "datasets/OSCD/processed/model_inputs/"
    "paris/paris_model_dataset.npz"
)

PROB_PATH = "validation_analysis/paris_probability_map.npy"

OUTPUT_PATH = (
    "validation_analysis/paris_error_analysis.png"
)

with np.load(DATA_PATH) as data:
    X = data["X"]
    y = data["y"].astype(bool)

prob = np.load(PROB_PATH)

threshold = 0.95
pred = prob >= threshold

# Pixel-level error categories
tp = pred & y
fp = pred & ~y
fn = ~pred & y

# Create RGB image from B04, B03, B02
rgb = np.stack(
    [X[0, 3], X[0, 2], X[0, 1]],
    axis=-1
)

rgb = np.clip(rgb, 0, 1)

# Error map: green=TP, red=FP, blue=FN
error_map = np.zeros((*y.shape, 3), dtype=np.float32)

error_map[tp] = [0, 1, 0]
error_map[fp] = [1, 0, 0]
error_map[fn] = [0, 0.4, 1]

# Overlay errors on earlier RGB image
overlay = rgb.copy()
overlay_mask = tp | fp | fn

overlay[overlay_mask] = (
    0.35 * rgb[overlay_mask]
    + 0.65 * error_map[overlay_mask]
)

fig, axes = plt.subplots(1, 3, figsize=(18, 7))

axes[0].imshow(rgb)
axes[0].set_title("Earlier Satellite Image")

axes[1].imshow(error_map)
axes[1].set_title("Prediction Errors")

axes[2].imshow(overlay)
axes[2].set_title("Errors Overlaid on Satellite Image")

for ax in axes:
    ax.axis("off")

fig.suptitle(
    "EarthLens - Paris Prediction Error Analysis "
    "(Threshold 0.95)",
    fontsize=15
)

plt.tight_layout()

os.makedirs("validation_analysis", exist_ok=True)

plt.savefig(OUTPUT_PATH, dpi=200, bbox_inches="tight")
plt.show()

print("Threshold:", threshold)
print("True Positives:", int(tp.sum()))
print("False Positives:", int(fp.sum()))
print("False Negatives:", int(fn.sum()))
print("Saved:", OUTPUT_PATH)
