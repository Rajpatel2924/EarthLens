
import numpy as np
import rasterio
from pathlib import Path

# ============================================================
# 1. PATH CONFIGURATION
# ============================================================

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

# ============================================================
# 2. BAND LOADING FUNCTION
# ============================================================

def load_band(folder, band_name):

    with rasterio.open(folder / f"{band_name}.tif") as src:
        return src.read(1).astype(np.float32)


# ============================================================
# 3. SPECTRAL INDEX CALCULATION
# ============================================================

def calculate_index(band_a, band_b, operation):

    if operation == "NDVI":
        numerator = band_a - band_b

    elif operation == "NDWI":
        numerator = band_a - band_b

    elif operation == "NDBI":
        numerator = band_a - band_b

    else:
        raise ValueError("Unknown spectral index")

    denominator = band_a + band_b

    # Prevent division by zero.
    index = np.full(
        band_a.shape,
        np.nan,
        dtype=np.float32
    )

    mathematical_valid = (
        np.isfinite(band_a) &
        np.isfinite(band_b) &
        np.isfinite(denominator) &
        (denominator != 0)
    )

    np.divide(
        numerator,
        denominator,
        out=index,
        where=mathematical_valid
    )

    return index, mathematical_valid


# ============================================================
# 4. INDEX VALIDATION FUNCTION
# ============================================================

def inspect_index(name, band_a, band_b, index):

    total_pixels = index.size

    zero_pixels = (band_a == 0) | (band_b == 0)

    non_finite = ~np.isfinite(index)

    denominator = band_a + band_b

    zero_denominator = denominator == 0

    # Strict input-quality mask:
    # both bands must be finite and strictly positive.
    strict_valid = (
        np.isfinite(band_a) &
        np.isfinite(band_b) &
        np.isfinite(denominator) &
        (band_a > 0) &
        (band_b > 0) &
        (denominator > 0) &
        np.isfinite(index)
    )

    values = index[strict_valid]

    print("\n" + "-" * 60)
    print(f"{name} VALIDATION")
    print("-" * 60)

    print("Total pixels:", total_pixels)

    print(
        "Pixels with zero input band:",
        np.count_nonzero(zero_pixels)
    )

    print(
        "Zero denominator pixels:",
        np.count_nonzero(zero_denominator)
    )

    print(
        "Non-finite index pixels:",
        np.count_nonzero(non_finite)
    )

    print(
        "Strict valid pixels:",
        np.count_nonzero(strict_valid)
    )

    print(
        "Strict invalid pixels:",
        total_pixels - np.count_nonzero(strict_valid)
    )

    if values.size > 0:

        print("\nIndex statistics (strict valid pixels):")

        print("Minimum:", np.min(values))
        print("Maximum:", np.max(values))
        print("Mean:", np.mean(values))
        print("Median:", np.median(values))
        print("2nd percentile:", np.percentile(values, 2))
        print("98th percentile:", np.percentile(values, 98))

        # Expected normalized difference index range.
        outside_range = (
            (values < -1.0001) |
            (values > 1.0001)
        )

        print(
            "Values outside expected [-1, 1] range:",
            np.count_nonzero(outside_range)
        )

    else:
        print("WARNING: No strictly valid pixels found.")

    return index, strict_valid


# ============================================================
# 5. VALIDATE BOTH DATES
# ============================================================

for date_name, folder_name in DATES.items():

    print("\n" + "=" * 65)
    print(f"{date_name.upper()} DATE - SPECTRAL INDEX VALIDATION")
    print("=" * 65)

    folder = IMAGE_ROOT / CITY / folder_name

    # Load required bands.
    b03 = load_band(folder, "B03")
    b04 = load_band(folder, "B04")
    b08 = load_band(folder, "B08")
    b11 = load_band(folder, "B11")

    # Ensure all bands have identical dimensions.
    shapes = {
        b03.shape,
        b04.shape,
        b08.shape,
        b11.shape
    }

    if len(shapes) != 1:
        raise ValueError(
            f"Band dimension mismatch in {date_name} date: {shapes}"
        )

    print("Image shape:", b08.shape)

    # NDVI = (NIR - Red) / (NIR + Red)
    ndvi, _ = calculate_index(
        b08, b04, "NDVI"
    )

    # NDWI = (Green - NIR) / (Green + NIR)
    ndwi, _ = calculate_index(
        b03, b08, "NDWI"
    )

    # NDBI = (SWIR - NIR) / (SWIR + NIR)
    ndbi, _ = calculate_index(
        b11, b08, "NDBI"
    )

    # Validate all three indices.
    inspect_index(
        "NDVI", b08, b04, ndvi
    )

    inspect_index(
        "NDWI", b03, b08, ndwi
    )

    inspect_index(
        "NDBI", b11, b08, ndbi
    )


# ============================================================
# 6. COMPLETION
# ============================================================

print("\n" + "=" * 65)
print("SPECTRAL INDEX VALIDATION COMPLETED")
print("=" * 65)
