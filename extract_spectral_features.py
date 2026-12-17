
import numpy as np
import rasterio
import matplotlib.pyplot as plt
from pathlib import Path


# =====================================================
# 1. PATH CONFIGURATION
# =====================================================

ROOT = Path.home() / "EarthLens" / "datasets" / "OSCD"

IMAGE_ROOT = (
    ROOT / "images" /
    "Onera Satellite Change Detection dataset - Images"
)

CITY = "paris"

OUTPUT = (
    ROOT / "processed" / CITY /
    "spectral_features"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

DATES = {
    "Earlier": "imgs_1_rect",
    "Later": "imgs_2_rect"
}

INDEX_NAMES = ["NDVI", "NDWI", "NDBI"]

COLORMAPS = {
    "NDVI": "RdYlGn",
    "NDWI": "BrBG",
    "NDBI": "RdYlBu_r"
}

EPSILON = 1e-8


# =====================================================
# 2. LOAD REQUIRED SPECTRAL BANDS
# =====================================================

def load_band(folder, band_name):

    file_path = folder / f"{band_name}.tif"

    if not file_path.exists():
        raise FileNotFoundError(
            f"Band file not found: {file_path}"
        )

    with rasterio.open(file_path) as src:

        image = src.read(1).astype(np.float32)

    return image


def load_required_bands(folder):

    bands = {}

    required_bands = [
        "B03",
        "B04",
        "B08",
        "B11"
    ]

    for band in required_bands:

        bands[band] = load_band(folder, band)

    shapes = {
        image.shape
        for image in bands.values()
    }

    if len(shapes) != 1:

        raise ValueError(
            f"Band dimensions do not match in {folder}"
        )

    print("Loaded bands:", list(bands.keys()))

    print(
        "Image dimensions:",
        next(iter(shapes))
    )

    return bands


# =====================================================
# 3. SAFE NORMALIZED DIFFERENCE CALCULATION
# =====================================================

def normalized_difference(a, b):

    denominator = a + b

    result = np.full(
        a.shape,
        np.nan,
        dtype=np.float32
    )

    valid = (
        np.isfinite(a) &
        np.isfinite(b) &
        np.isfinite(denominator) &
        (np.abs(denominator) > EPSILON)
    )

    np.divide(
        a - b,
        denominator,
        out=result,
        where=valid
    )

    return result


# =====================================================
# 4. CALCULATE SPECTRAL INDICES
# =====================================================

def calculate_indices(bands):

    # -------------------------------------------------
    # NDVI = (NIR - RED) / (NIR + RED)
    # -------------------------------------------------

    ndvi = normalized_difference(
        bands["B08"],
        bands["B04"]
    )

    # -------------------------------------------------
    # NDWI = (GREEN - NIR) / (GREEN + NIR)
    # -------------------------------------------------

    ndwi = normalized_difference(
        bands["B03"],
        bands["B08"]
    )

    # -------------------------------------------------
    # NDBI = (SWIR - NIR) / (SWIR + NIR)
    # -------------------------------------------------

    ndbi = normalized_difference(
        bands["B11"],
        bands["B08"]
    )

    # -------------------------------------------------
    # NDBI VALIDITY MASK
    #
    # Earlier image contains six B11 zero-valued
    # observations. Exclude these from NDBI.
    #
    # Do not modify the original B11 image.
    # -------------------------------------------------

    ndbi_valid = (
        np.isfinite(bands["B11"]) &
        np.isfinite(bands["B08"]) &
        (bands["B11"] > 0) &
        (bands["B08"] > 0)
    )

    ndbi[~ndbi_valid] = np.nan

    return {
        "NDVI": ndvi,
        "NDWI": ndwi,
        "NDBI": ndbi
    }


# =====================================================
# 5. SAVE VALIDITY MASKS
# =====================================================

def save_validity_masks(date_name, indices):

    print("\nVALIDITY MASK INFORMATION")

    for name, image in indices.items():

        valid_mask = np.isfinite(image)

        invalid_mask = ~valid_mask

        valid_count = np.count_nonzero(valid_mask)

        invalid_count = np.count_nonzero(invalid_mask)

        np.save(
            OUTPUT /
            f"{date_name.lower()}_{name.lower()}_valid_mask.npy",
            valid_mask
        )

        print(
            f"{name}: "
            f"Valid={valid_count}, "
            f"Invalid={invalid_count}"
        )


# =====================================================
# 6. ANALYZE EACH DATE
# =====================================================

def analyze_date(date_name, folder_name):

    print("\n" + "=" * 65)

    print(date_name.upper(), "DATE")

    print("=" * 65)

    folder = IMAGE_ROOT / CITY / folder_name

    bands = load_required_bands(folder)

    indices = calculate_indices(bands)

    # Save index arrays and print statistics

    for name, image in indices.items():

        valid_values = image[np.isfinite(image)]

        if valid_values.size == 0:

            raise ValueError(
                f"No valid values found in {name}"
            )

        np.save(
            OUTPUT /
            f"{date_name.lower()}_{name.lower()}.npy",
            image
        )

        print("\n" + name)

        print("Minimum:", np.min(valid_values))

        print("Maximum:", np.max(valid_values))

        print("Mean:", np.mean(valid_values))

        print("Median:", np.median(valid_values))

        print("Valid pixels:", valid_values.size)

        print(
            "Invalid pixels:",
            image.size - valid_values.size
        )

    # Save validity masks

    save_validity_masks(
        date_name,
        indices
    )

    return indices


# =====================================================
# 7. PROCESS BOTH DATES
# =====================================================

earlier = analyze_date(
    "Earlier",
    DATES["Earlier"]
)

later = analyze_date(
    "Later",
    DATES["Later"]
)


# =====================================================
# 8. VISUALIZE SPECTRAL INDICES
# =====================================================

fig, axes = plt.subplots(
    2,
    3,
    figsize=(17, 11)
)

for column, name in enumerate(INDEX_NAMES):

    for row, date_indices in enumerate(
        [earlier, later]
    ):

        image = date_indices[name]

        im = axes[row, column].imshow(
            image,
            cmap=COLORMAPS[name],
            vmin=-1,
            vmax=1
        )

        date_label = (
            "Earlier Date"
            if row == 0
            else "Later Date"
        )

        axes[row, column].set_title(
            f"{date_label} - {name}"
        )

        axes[row, column].axis("off")

        fig.colorbar(
            im,
            ax=axes[row, column],
            fraction=0.046,
            pad=0.04
        )

plt.suptitle(
    f"EarthLens - {CITY.title()} Spectral Indices",
    fontsize=16
)

plt.tight_layout()

figure_path = (
    OUTPUT / "spectral_indices_comparison.png"
)

plt.savefig(
    figure_path,
    dpi=200,
    bbox_inches="tight"
)

print("\nVisualization saved:", figure_path)


# =====================================================
# 9. CALCULATE TEMPORAL DIFFERENCES
# =====================================================

print("\n" + "=" * 65)

print("TEMPORAL SPECTRAL DIFFERENCES")

print("=" * 65)

for name in INDEX_NAMES:

    earlier_image = earlier[name]

    later_image = later[name]

    # Only compare pixels valid in both dates.

    common_valid = (
        np.isfinite(earlier_image) &
        np.isfinite(later_image)
    )

    difference = np.full(
        earlier_image.shape,
        np.nan,
        dtype=np.float32
    )

    difference[common_valid] = (
        later_image[common_valid] -
        earlier_image[common_valid]
    )

    valid_differences = difference[common_valid]

    if valid_differences.size == 0:

        raise ValueError(
            f"No common valid pixels for {name}"
        )

    # Save temporal difference

    np.save(
        OUTPUT / f"{name.lower()}_difference.npy",
        difference
    )

    # Save common validity mask

    np.save(
        OUTPUT /
        f"{name.lower()}_difference_valid_mask.npy",
        common_valid
    )

    print("\n" + name + " difference")

    print(
        "Valid comparison pixels:",
        valid_differences.size
    )

    print(
        "Invalid comparison pixels:",
        difference.size - valid_differences.size
    )

    print(
        "Mean difference:",
        np.mean(valid_differences)
    )

    print(
        "Mean absolute difference:",
        np.mean(np.abs(valid_differences))
    )

    print(
        "Maximum absolute difference:",
        np.max(np.abs(valid_differences))
    )


# =====================================================
# 10. FINAL OUTPUT SUMMARY
# =====================================================

print("\n" + "=" * 65)

print("SPECTRAL FEATURE EXTRACTION COMPLETED")

print("=" * 65)

print("\nCity:", CITY)

print("\nOutput directory:")

print(OUTPUT)

print("\nGenerated files:")

for file_path in sorted(OUTPUT.iterdir()):

    if file_path.is_file():

        print(" -", file_path.name)

print("\nVisualization:")

print(figure_path)

print("\nOriginal satellite images were not modified.")

plt.show()
