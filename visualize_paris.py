
import numpy as np
import matplotlib.pyplot as plt
import rasterio
from pathlib import Path

ROOT = Path.home() / "EarthLens" / "datasets" / "OSCD"

IMAGE_ROOT = (
    ROOT / "images" /
    "Onera Satellite Change Detection dataset - Images"
)

LABEL_ROOT = (
    ROOT / "train_labels" /
    "Onera Satellite Change Detection dataset - Train Labels"
)

CITY = "paris"

BANDS = [
    "B01", "B02", "B03", "B04",
    "B05", "B06", "B07", "B08",
    "B8A", "B09", "B10", "B11", "B12"
]


def load_image(folder):
    arrays = []

    for band in BANDS:
        with rasterio.open(folder / f"{band}.tif") as src:
            arrays.append(src.read(1).astype(np.float32))

    return np.stack(arrays, axis=0)


city_folder = IMAGE_ROOT / CITY

image1 = load_image(city_folder / "imgs_1_rect")
image2 = load_image(city_folder / "imgs_2_rect")

mask_path = LABEL_ROOT / CITY / "cm" / f"{CITY}-cm.tif"

with rasterio.open(mask_path) as src:
    mask = src.read(1)

print("Mask class distribution:")

values, counts = np.unique(mask, return_counts=True)

for value, count in zip(values, counts):
    print(f"Class {value}: {count} pixels ({count / mask.size * 100:.2f}%)")


def create_rgb(image):
    # Band indices: B04=3, B03=2, B02=1
    rgb = np.stack(
        [image[3], image[2], image[1]],
        axis=-1
    )

    # Use percentile stretching for display only
    low, high = np.percentile(rgb, [2, 98])

    rgb = np.clip((rgb - low) / (high - low + 1e-8), 0, 1)

    return rgb


rgb1 = create_rgb(image1)
rgb2 = create_rgb(image2)

fig, axes = plt.subplots(1, 3, figsize=(17, 6))

axes[0].imshow(rgb1)
axes[0].set_title("Earlier Satellite Image")

axes[1].imshow(rgb2)
axes[1].set_title("Later Satellite Image")

axes[2].imshow(mask, cmap="viridis", interpolation="nearest")
axes[2].set_title("Original Ground Truth Mask")

for ax in axes:
    ax.axis("off")

plt.tight_layout()

output = ROOT / "paris_visualization.png"
plt.savefig(output, dpi=200, bbox_inches="tight")

print(f"\nVisualization saved to: {output}")

plt.show()
