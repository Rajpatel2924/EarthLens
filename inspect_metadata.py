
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


def inspect_metadata(folder, date_name):

    print(f"\n{'=' * 20} {date_name} {'=' * 20}")

    for band in BANDS:

        path = folder / f"{band}.tif"

        with rasterio.open(path) as src:

            data = src.read(1)
            valid = src.read_masks(1) > 0

            p98 = np.percentile(data[valid], 98)
            p99 = np.percentile(data[valid], 99)
            p999 = np.percentile(data[valid], 99.9)

            extreme = valid & (data > p999)

            print(f"\nBand: {band}")
            print("NoData metadata:", src.nodata)
            print("Data type:", src.dtypes[0])
            print("Valid pixels:", np.count_nonzero(valid))
            print("Invalid pixels:", np.count_nonzero(~valid))
            print("98th percentile:", p98)
            print("99th percentile:", p99)
            print("99.9th percentile:", p999)
            print("Pixels above 99.9th percentile:",
                  np.count_nonzero(extreme))

            if np.any(extreme):
                coordinates = np.argwhere(extreme)

                print("First 5 extreme pixel coordinates (row, col):")
                print(coordinates[:5].tolist())

            if band == "B02":
                print("GeoTIFF CRS:", src.crs)
                print("GeoTIFF transform:", src.transform)
                print("GeoTIFF dimensions:", src.width, src.height)
                print("GeoTIFF tags:", src.tags())


city_folder = IMAGE_ROOT / CITY

inspect_metadata(
    city_folder / "imgs_1_rect",
    "EARLIER DATE"
)

inspect_metadata(
    city_folder / "imgs_2_rect",
    "LATER DATE"
)

print("\nMetadata inspection completed!")
