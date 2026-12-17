
import rasterio
import numpy as np
from pathlib import Path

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


def inspect_date(folder, date_name):

    print(f"\n========== {date_name} ==========")

    arrays = []

    for band in BANDS:

        path = folder / f"{band}.tif"

        with rasterio.open(path) as src:
            data = src.read(1).astype(np.float32)
            arrays.append(data)

        print(f"\nBand: {band}")
        print("  Minimum:", np.min(data))
        print("  Maximum:", np.max(data))
        print("  Mean:", round(float(np.mean(data)), 2))
        print("  Median:", np.median(data))
        print("  2nd percentile:", np.percentile(data, 2))
        print("  98th percentile:", np.percentile(data, 98))
        print("  Zero pixels:", np.count_nonzero(data == 0))
        print("  Zero percentage:",
              round(np.mean(data == 0) * 100, 2), "%")

    image = np.stack(arrays, axis=0)

    # Pixels where all 13 bands are zero
    all_zero = np.all(image == 0, axis=0)

    print("\nAll-band zero pixels:", np.count_nonzero(all_zero))
    print(
        "All-band zero percentage:",
        round(np.mean(all_zero) * 100, 2),
        "%"
    )

    # Pixels where at least one band is zero
    any_zero = np.any(image == 0, axis=0)

    print("Pixels with at least one zero band:",
          np.count_nonzero(any_zero))

    return image


city_folder = IMAGE_ROOT / CITY

image1 = inspect_date(
    city_folder / "imgs_1_rect",
    "EARLIER DATE"
)

image2 = inspect_date(
    city_folder / "imgs_2_rect",
    "LATER DATE"
)

print("\n========== FINAL COMPARISON ==========")

print("Earlier image shape:", image1.shape)
print("Later image shape:", image2.shape)

print("\nQuality inspection completed!")
