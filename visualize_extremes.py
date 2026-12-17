
import numpy as np
import rasterio
import matplotlib.pyplot as plt
from pathlib import Path

# --------------------------------------------------
# 1. Dataset paths and configuration
# --------------------------------------------------

ROOT = Path.home() / "EarthLens" / "datasets" / "OSCD"

IMAGE_ROOT = (
    ROOT / "images" /
    "Onera Satellite Change Detection dataset - Images"
)

CITY = "paris"

BANDS = ["B02", "B03", "B04"]


# --------------------------------------------------
# 2. Load RGB image and B02 band
# --------------------------------------------------

def load_rgb(folder):
    arrays = {}

    for band in BANDS:
        file_path = folder / f"{band}.tif"

        with rasterio.open(file_path) as src:
            arrays[band] = src.read(1).astype(np.float32)

    # Sentinel-2 RGB:
    # Red   = B04
    # Green = B03
    # Blue  = B02

    rgb = np.stack(
        [
            arrays["B04"],
            arrays["B03"],
            arrays["B02"]
        ],
        axis=-1
    )

    return rgb, arrays["B02"]


# --------------------------------------------------
# 3. Load both dates
# --------------------------------------------------

city_folder = IMAGE_ROOT / CITY

date1_folder = city_folder / "imgs_1_rect"
date2_folder = city_folder / "imgs_2_rect"

rgb1, blue1 = load_rgb(date1_folder)
rgb2, blue2 = load_rgb(date2_folder)

print("Earlier RGB shape:", rgb1.shape)
print("Later RGB shape:", rgb2.shape)


# --------------------------------------------------
# 4. Apply common RGB contrast stretching
# --------------------------------------------------

combined = np.concatenate(
    [
        rgb1.reshape(-1, 3),
        rgb2.reshape(-1, 3)
    ],
    axis=0
)

low = np.percentile(combined, 2)
high = np.percentile(combined, 98)


def stretch(rgb):
    return np.clip(
        (rgb - low) / (high - low + 1e-8),
        0,
        1
    )


rgb1_display = stretch(rgb1)
rgb2_display = stretch(rgb2)


# --------------------------------------------------
# 5. Detect extreme B02 pixels
# --------------------------------------------------

threshold1 = np.percentile(blue1, 99.9)
threshold2 = np.percentile(blue2, 99.9)

extreme1 = blue1 > threshold1
extreme2 = blue2 > threshold2


# --------------------------------------------------
# 6. Create transparent red overlays
# --------------------------------------------------

# RGBA format:
# R = Red
# G = Green
# B = Blue
# A = Transparency

overlay1 = np.zeros(
    (*extreme1.shape, 4),
    dtype=np.float32
)

overlay2 = np.zeros(
    (*extreme2.shape, 4),
    dtype=np.float32
)

# Only extreme pixels receive red colour.
# All other pixels remain fully transparent.

overlay1[extreme1] = [1, 0, 0, 0.85]
overlay2[extreme2] = [1, 0, 0, 0.85]


# --------------------------------------------------
# 7. Visualize both dates and extreme pixels
# --------------------------------------------------

fig, axes = plt.subplots(
    2, 2,
    figsize=(14, 12)
)

# Earlier date - Original RGB
axes[0, 0].imshow(rgb1_display)

axes[0, 0].set_title(
    "Earlier Date - RGB"
)

# Earlier date - RGB + red overlay
axes[0, 1].imshow(rgb1_display)
axes[0, 1].imshow(overlay1)

axes[0, 1].set_title(
    f"Earlier Date - High B02 Values (>{threshold1:.0f})"
)

# Later date - Original RGB
axes[1, 0].imshow(rgb2_display)

axes[1, 0].set_title(
    "Later Date - RGB"
)

# Later date - RGB + red overlay
axes[1, 1].imshow(rgb2_display)
axes[1, 1].imshow(overlay2)

axes[1, 1].set_title(
    f"Later Date - High B02 Values (>{threshold2:.0f})"
)


# --------------------------------------------------
# 8. Clean visualization
# --------------------------------------------------

for ax in axes.flat:
    ax.axis("off")

plt.tight_layout()


# --------------------------------------------------
# 9. Save visualization
# --------------------------------------------------

output = ROOT / "extreme_pixels_visualization.png"

plt.savefig(
    output,
    dpi=200,
    bbox_inches="tight"
)


# --------------------------------------------------
# 10. Print results
# --------------------------------------------------

print("\n========== EXTREME PIXEL ANALYSIS ==========")

print("Earlier B02 threshold:", threshold1)
print("Later B02 threshold:", threshold2)

print(
    "Earlier extreme pixels:",
    np.count_nonzero(extreme1)
)

print(
    "Later extreme pixels:",
    np.count_nonzero(extreme2)
)

print("RGB display lower limit:", low)
print("RGB display upper limit:", high)

print("\nVisualization saved at:")
print(output)

print("============================================")

plt.show()
