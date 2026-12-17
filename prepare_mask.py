
import rasterio
import numpy as np
from pathlib import Path
from PIL import Image

ROOT = Path.home() / "EarthLens" / "datasets" / "OSCD"

LABEL_ROOT = (
    ROOT / "train_labels" /
    "Onera Satellite Change Detection dataset - Train Labels"
)

OUTPUT_DIR = ROOT / "processed" / "paris"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Original TIFF mask
mask_path = LABEL_ROOT / "paris" / "cm" / "paris-cm.tif"

with rasterio.open(mask_path) as src:
    original_mask = src.read(1)

# Convert:
# 1 = unchanged -> 0
# 2 = changed   -> 1

binary_mask = (original_mask == 2).astype(np.uint8)

# Calculate pixel statistics
total_pixels = binary_mask.size
changed_pixels = np.count_nonzero(binary_mask)
unchanged_pixels = total_pixels - changed_pixels

print("========== BINARY MASK SUMMARY ==========")

print("Mask shape:", binary_mask.shape)
print("Mask dtype:", binary_mask.dtype)
print("Unique values:", np.unique(binary_mask))

print("\nUnchanged pixels:", unchanged_pixels)
print("Changed pixels:", changed_pixels)

print(
    "Unchanged percentage:",
    round(unchanged_pixels / total_pixels * 100, 2), "%"
)

print(
    "Changed percentage:",
    round(changed_pixels / total_pixels * 100, 2), "%"
)

# Save numerical mask
npy_path = OUTPUT_DIR / "paris_binary_mask.npy"
np.save(npy_path, binary_mask)

# Save visual mask
png_path = OUTPUT_DIR / "paris_binary_mask.png"
Image.fromarray(binary_mask * 255).save(png_path)

print("\nSaved files:")
print(npy_path)
print(png_path)

print("\nMask preparation completed!")
