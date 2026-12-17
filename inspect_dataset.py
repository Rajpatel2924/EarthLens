import rasterio
import numpy as np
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


def load_bands(folder):
    arrays = []
    reference = None

    for band in BANDS:
        path = folder / f"{band}.tif"

        if not path.exists():
            raise FileNotFoundError(path)

        with rasterio.open(path) as src:
            data = src.read(1)

            if reference is None:
                reference = {
                    "height": src.height,
                    "width": src.width,
                    "crs": src.crs,
                    "transform": src.transform
                }
            else:
                if data.shape != (
                    reference["height"],
                    reference["width"]
                ):
                    raise ValueError(f"Shape mismatch: {path}")

                if src.crs != reference["crs"]:
                    raise ValueError(f"CRS mismatch: {path}")

                if not np.allclose(
                    tuple(src.transform),
                    tuple(reference["transform"]),
                    rtol=0,
                    atol=1e-8
                ):
                    raise ValueError(f"Transform mismatch: {path}")

            arrays.append(data)

            print(
                f"{band}: shape={data.shape}, "
                f"dtype={data.dtype}, "
                f"min={np.nanmin(data)}, "
                f"max={np.nanmax(data)}"
            )

    return np.stack(arrays, axis=0), reference


city_folder = IMAGE_ROOT / CITY

image1, meta1 = load_bands(city_folder / "imgs_1_rect")
image2, meta2 = load_bands(city_folder / "imgs_2_rect")

print("\n========== IMAGE SUMMARY ==========")
print("Earlier image:", image1.shape)
print("Later image:", image2.shape)

print("Earlier CRS:", meta1["crs"])
print("Later CRS:", meta2["crs"])

print("Same image grid:", (
    image1.shape == image2.shape
    and meta1["crs"] == meta2["crs"]
    and np.allclose(
        tuple(meta1["transform"]),
        tuple(meta2["transform"]),
        rtol=0,
        atol=1e-8
    )
))

mask_path = LABEL_ROOT / CITY / "cm" / f"{CITY}-cm.tif"

with rasterio.open(mask_path) as src:
    mask = src.read(1)

    print("\n========== MASK SUMMARY ==========")
    print("Mask shape:", mask.shape)
    print("Mask dtype:", mask.dtype)
    print("Mask unique values:", np.unique(mask))
    print("Mask CRS:", src.crs)
    print("Mask transform:", src.transform)

print("\nDataset inspection completed!")
