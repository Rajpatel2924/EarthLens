
import numpy as np
import rasterio
import matplotlib.pyplot as plt

from pathlib import Path


# ==================================================
# 1. DATASET CONFIGURATION
# ==================================================

ROOT = Path.home() / "EarthLens" / "datasets" / "OSCD"

IMAGE_ROOT = (
    ROOT / "images" /
    "Onera Satellite Change Detection dataset - Images"
)

CITY = "paris"

DATES = {
    "Earlier": "imgs_1_rect",
    "Later": "imgs_2_rect"
}


# ==================================================
# 2. LOAD REQUIRED SPECTRAL BANDS
# ==================================================

REQUIRED_BANDS = [
    "B02",  # Blue
    "B03",  # Green
    "B04",  # Red
    "B08",  # Near Infrared
    "B11"   # Shortwave Infrared
]


def load_bands(folder):

    data = {}

    for band in REQUIRED_BANDS:

        file_path = folder / f"{band}.tif"

        with rasterio.open(file_path) as src:

            data[band] = src.read(1).astype(
                np.float32
            )

    # Verify that every band has the same dimensions
    shapes = [
        data[band].shape
        for band in REQUIRED_BANDS
    ]

    if len(set(shapes)) != 1:
        raise ValueError(
            "Spectral band dimensions do not match!"
        )

    return data


# ==================================================
# 3. CREATE RGB IMAGE
# ==================================================

def create_rgb(data):

    rgb = np.stack(
        [
            data["B04"],
            data["B03"],
            data["B02"]
        ],
        axis=-1
    )

    return rgb


def stretch_rgb(rgb):

    # Use percentile stretching for display only
    low = np.percentile(rgb, 2)
    high = np.percentile(rgb, 98)

    return np.clip(
        (rgb - low) / (high - low + 1e-8),
        0,
        1
    )


# ==================================================
# 4. CLOUD AND SHADOW CANDIDATE DETECTION
# ==================================================

def detect_candidates(data):

    blue = data["B02"]
    green = data["B03"]
    red = data["B04"]
    nir = data["B08"]
    swir = data["B11"]

    # Calculate thresholds independently for each date

    blue_high = np.percentile(blue, 98)
    green_high = np.percentile(green, 98)
    red_high = np.percentile(red, 98)

    nir_high = np.percentile(nir, 95)
    swir_high = np.percentile(swir, 85)

    # Cloud candidate:
    # High visible-band values together with
    # elevated NIR and SWIR responses.

    cloud_candidates = (
        (blue > blue_high) &
        (green > green_high) &
        (red > red_high) &
        (nir > nir_high) &
        (swir > swir_high)
    )

    # Shadow candidate:
    # Unusually low visible and NIR values.
    #
    # These are dark-pixel candidates, not
    # confirmed cloud shadows.

    blue_low = np.percentile(blue, 5)
    green_low = np.percentile(green, 5)
    red_low = np.percentile(red, 5)
    nir_low = np.percentile(nir, 10)

    shadow_candidates = (
        (blue < blue_low) &
        (green < green_low) &
        (red < red_low) &
        (nir < nir_low)
    )

    return (
        cloud_candidates,
        shadow_candidates,
        {
            "blue_high": blue_high,
            "green_high": green_high,
            "red_high": red_high,
            "nir_high": nir_high,
            "swir_high": swir_high,
            "blue_low": blue_low,
            "green_low": green_low,
            "red_low": red_low,
            "nir_low": nir_low
        }
    )


# ==================================================
# 5. CREATE TRANSPARENT MASK OVERLAYS
# ==================================================

def create_overlay(
    cloud_mask,
    shadow_mask
):

    height, width = cloud_mask.shape

    overlay = np.zeros(
        (height, width, 4),
        dtype=np.float32
    )

    # Red = possible cloud
    overlay[cloud_mask] = [
        1.0, 0.0, 0.0, 0.85
    ]

    # Cyan = possible shadow/dark region
    overlay[shadow_mask] = [
        0.0, 1.0, 1.0, 0.85
    ]

    return overlay


# ==================================================
# 6. PROCESS BOTH DATES
# ==================================================

results = {}

for date_name, folder_name in DATES.items():

    print("\n" + "=" * 65)
    print(f"{date_name.upper()} DATE")
    print("=" * 65)

    folder = IMAGE_ROOT / CITY / folder_name

    data = load_bands(folder)

    rgb = create_rgb(data)

    rgb_display = stretch_rgb(rgb)

    (
        cloud_mask,
        shadow_mask,
        thresholds
    ) = detect_candidates(data)

    results[date_name] = {
        "rgb": rgb_display,
        "cloud": cloud_mask,
        "shadow": shadow_mask,
        "thresholds": thresholds
    }

    total_pixels = cloud_mask.size

    cloud_count = np.count_nonzero(cloud_mask)

    shadow_count = np.count_nonzero(shadow_mask)

    print("\nCloud candidate pixels:", cloud_count)

    print(
        "Cloud candidate percentage:",
        round(cloud_count / total_pixels * 100, 4),
        "%"
    )

    print("\nDark/shadow candidate pixels:", shadow_count)

    print(
        "Dark/shadow candidate percentage:",
        round(shadow_count / total_pixels * 100, 4),
        "%"
    )

    print("\nThresholds:")

    for name, value in thresholds.items():

        print(f"{name}: {value:.2f}")


# ==================================================
# 7. VISUALIZE RESULTS
# ==================================================

fig, axes = plt.subplots(
    2,
    2,
    figsize=(15, 12)
)

for row, date_name in enumerate(
    ["Earlier", "Later"]
):

    result = results[date_name]

    rgb = result["rgb"]

    cloud_mask = result["cloud"]

    shadow_mask = result["shadow"]

    overlay = create_overlay(
        cloud_mask,
        shadow_mask
    )

    # Original RGB image
    axes[row, 0].imshow(rgb)

    axes[row, 0].set_title(
        f"{date_name} Date - Original RGB"
    )

    # RGB + candidate overlays
    axes[row, 1].imshow(rgb)

    axes[row, 1].imshow(overlay)

    axes[row, 1].set_title(
        f"{date_name} Date - Cloud/Shadow Candidates"
    )

    axes[row, 0].axis("off")
    axes[row, 1].axis("off")


plt.tight_layout()


# ==================================================
# 8. SAVE VISUALIZATION
# ==================================================

visualization_path = (
    ROOT / "cloud_shadow_assessment.png"
)

plt.savefig(
    visualization_path,
    dpi=200,
    bbox_inches="tight"
)


# ==================================================
# 9. SAVE CANDIDATE MASKS
# ==================================================

OUTPUT_DIR = (
    ROOT / "processed" / CITY /
    "quality_assessment"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

for date_name, result in results.items():

    np.save(
        OUTPUT_DIR / f"{date_name.lower()}_cloud_candidates.npy",
        result["cloud"]
    )

    np.save(
        OUTPUT_DIR / f"{date_name.lower()}_shadow_candidates.npy",
        result["shadow"]
    )


# ==================================================
# 10. FINAL REPORT
# ==================================================

print("\n" + "=" * 65)
print("CLOUD AND SHADOW ASSESSMENT COMPLETED")
print("=" * 65)

print("\nVisualization:")
print(visualization_path)

print("\nCandidate masks saved in:")
print(OUTPUT_DIR)

print("\nLegend:")
print("RED  = Potential cloud candidates")
print("CYAN = Potential shadow/dark candidates")

print("\nIMPORTANT:")
print("These are heuristic candidate masks.")
print("They are not validated cloud/shadow classifications.")
print("Original satellite imagery has not been modified.")

print("=" * 65)

plt.show()
