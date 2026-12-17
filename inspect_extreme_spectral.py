
import numpy as np
import rasterio
from pathlib import Path
import csv

# --------------------------------------------------
# 1. Dataset configuration
# --------------------------------------------------

ROOT = Path.home() / "EarthLens" / "datasets" / "OSCD"

IMAGE_ROOT = (
    ROOT / "images" /
    "Onera Satellite Change Detection dataset - Images"
)

CITY = "paris"

BANDS = [
    "B01", "B02", "B03", "B04",
    "B05", "B06", "B07", "B08",
    "B8A", "B09", "B10", "B11", "B12"
]

DATES = {
    "Earlier": "imgs_1_rect",
    "Later": "imgs_2_rect"
}


# --------------------------------------------------
# 2. Load all 13 spectral bands
# --------------------------------------------------

def load_bands(folder):

    data = {}

    for band in BANDS:

        file_path = folder / f"{band}.tif"

        with rasterio.open(file_path) as src:
            data[band] = src.read(1).astype(np.float32)

    return data


# --------------------------------------------------
# 3. Analyze extreme and background pixels
# --------------------------------------------------

def analyze_date(date_name, folder_name):

    print("\n" + "=" * 75)
    print(f"{date_name.upper()} DATE SPECTRAL ANALYSIS")
    print("=" * 75)

    folder = IMAGE_ROOT / CITY / folder_name

    data = load_bands(folder)

    # Check that all bands have identical dimensions
    shapes = [data[band].shape for band in BANDS]

    if len(set(shapes)) != 1:
        raise ValueError("Band dimensions do not match!")

    # B02 is used to identify extreme pixels
    blue = data["B02"]

    threshold = np.percentile(blue, 99.9)

    extreme_mask = blue > threshold
    background_mask = ~extreme_mask

    print(f"\nB02 threshold: {threshold:.2f}")

    print(
        "Extreme pixels:",
        np.count_nonzero(extreme_mask)
    )

    print(
        "Background pixels:",
        np.count_nonzero(background_mask)
    )

    print("\nSPECTRAL COMPARISON")
    print("-" * 75)

    print(
        f"{'Band':<8}"
        f"{'Extreme Median':>18}"
        f"{'Background Median':>21}"
        f"{'Extreme P90':>16}"
    )

    print("-" * 75)

    results = []

    for band in BANDS:

        image = data[band]

        extreme_values = image[extreme_mask]
        background_values = image[background_mask]

        extreme_median = np.median(extreme_values)
        background_median = np.median(background_values)

        extreme_p90 = np.percentile(
            extreme_values, 90
        )

        print(
            f"{band:<8}"
            f"{extreme_median:>18.2f}"
            f"{background_median:>21.2f}"
            f"{extreme_p90:>16.2f}"
        )

        results.append({
            "date": date_name,
            "band": band,
            "threshold_B02": threshold,
            "extreme_pixels": len(extreme_values),
            "extreme_median": extreme_median,
            "background_median": background_median,
            "extreme_p90": extreme_p90
        })

    return results


# --------------------------------------------------
# 4. Analyze both dates
# --------------------------------------------------

all_results = []

for date_name, folder_name in DATES.items():

    results = analyze_date(
        date_name,
        folder_name
    )

    all_results.extend(results)


# --------------------------------------------------
# 5. Save results to CSV
# --------------------------------------------------

output_file = ROOT / "extreme_spectral_analysis.csv"

with open(output_file, "w", newline="") as file:

    fieldnames = [
        "date",
        "band",
        "threshold_B02",
        "extreme_pixels",
        "extreme_median",
        "background_median",
        "extreme_p90"
    ]

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(all_results)


# --------------------------------------------------
# 6. Final status
# --------------------------------------------------

print("\n" + "=" * 75)
print("SPECTRAL ANALYSIS COMPLETED")
print("=" * 75)

print("Total bands analyzed:", len(BANDS))
print("Dates analyzed:", len(DATES))
print("Total records:", len(all_results))

print("\nCSV saved at:")
print(output_file)
