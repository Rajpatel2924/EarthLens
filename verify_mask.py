
import rasterio
import numpy as np
from PIL import Image
from pathlib import Path

ROOT = Path.home() / "EarthLens" / "datasets" / "OSCD"

LABEL_ROOT = (
    ROOT / "train_labels" /
    "Onera Satellite Change Detection dataset - Train Labels"
)

CITY = "paris"

tif_path = LABEL_ROOT / CITY / "cm" / f"{CITY}-cm.tif"
png_path = LABEL_ROOT / CITY / "cm" / "cm.png"

# Load TIFF
with rasterio.open(tif_path) as src:
    tif_mask = src.read(1)

# Load PNG
png_mask = np.array(Image.open(png_path).convert("RGBA"))

print("TIFF shape:", tif_mask.shape)
print("PNG shape:", png_mask.shape)

print("\n========== TIFF VALUES ==========")

values, counts = np.unique(tif_mask, return_counts=True)

for value, count in zip(values, counts):
    print(f"Value {value}: {count} pixels")

print("\n========== PNG CHANNEL VALUES ==========")

channel_names = ["Red", "Green", "Blue", "Alpha"]

for i, name in enumerate(channel_names):
    values, counts = np.unique(
        png_mask[:, :, i],
        return_counts=True
    )

    print(f"\n{name} channel:")

    for value, count in zip(values, counts):
        print(f"Value {value}: {count} pixels")

print("\n========== UNIQUE RGBA COLORS ==========")

colors, counts = np.unique(
    png_mask.reshape(-1, 4),
    axis=0,
    return_counts=True
)

for color, count in zip(colors, counts):
    print(f"RGBA {color.tolist()}: {count} pixels")

print("\n========== CHANNEL COMPARISON ==========")

for i, name in enumerate(channel_names):
    channel = png_mask[:, :, i]

    print(f"\nComparing TIFF with PNG {name}:")

    for tif_value in np.unique(tif_mask):
        selected = tif_mask == tif_value

        png_values, counts = np.unique(
            channel[selected],
            return_counts=True
        )

        print(f"TIFF value {tif_value}:")

        for value, count in zip(png_values, counts):
            print(f"  PNG value {value}: {count} pixels")

print("\nMask inspection completed.")
