
import csv
import json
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

TRAIN_LABEL_ROOT = (
    ROOT / "train_labels" /
    "Onera Satellite Change Detection dataset - Train Labels"
)

TEST_LABEL_ROOT = (
    ROOT / "test_labels" /
    "Onera Satellite Change Detection dataset - Test Labels"
)

OUTPUT_ROOT = (
    ROOT / "processed" / "prepared"
)

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. DATASET CONFIGURATION
# ============================================================

BANDS = [
    "B01", "B02", "B03", "B04",
    "B05", "B06", "B07", "B08",
    "B8A", "B09", "B10", "B11", "B12"
]

DATE_FOLDERS = {
    "earlier": "imgs_1_rect",
    "later": "imgs_2_rect"
}

SPLITS = {
    "TRAIN": {
        "image_split_file": IMAGE_ROOT / "train.txt",
        "label_root": TRAIN_LABEL_ROOT
    },
    "TEST": {
        "image_split_file": IMAGE_ROOT / "test.txt",
        "label_root": TEST_LABEL_ROOT
    }
}


# ============================================================
# 3. READ OFFICIAL CITY SPLITS
# ============================================================

def read_city_list(file_path):

    if not file_path.exists():
        raise FileNotFoundError(
            f"Split file not found: {file_path}"
        )

    content = file_path.read_text().strip()

    cities = [
        city.strip()
        for city in content.replace("\n", ",").split(",")
        if city.strip()
    ]

    return cities


# ============================================================
# 4. LOAD ONE SPECTRAL BAND
# ============================================================

def load_band(folder, band_name):

    file_path = folder / f"{band_name}.tif"

    if not file_path.exists():
        raise FileNotFoundError(
            f"Missing spectral band: {file_path}"
        )

    with rasterio.open(file_path) as src:

        image = src.read(1)

        if image.dtype != np.uint16:
            raise TypeError(
                f"Unexpected dtype {image.dtype} in {file_path}"
            )

    return image


# ============================================================
# 5. LOAD AND STACK ALL 13 BANDS
# ============================================================

def load_image_date(city, folder_name):

    folder = IMAGE_ROOT / city / folder_name

    if not folder.exists():
        raise FileNotFoundError(
            f"Image folder not found: {folder}"
        )

    band_arrays = []

    reference_shape = None

    for band_name in BANDS:

        image = load_band(folder, band_name)

        if reference_shape is None:
            reference_shape = image.shape

        elif image.shape != reference_shape:
            raise ValueError(
                f"Dimension mismatch in {city}, "
                f"{folder_name}, {band_name}: "
                f"{image.shape} != {reference_shape}"
            )

        band_arrays.append(image)

    # Shape: (13, height, width)
    stacked_image = np.stack(
        band_arrays,
        axis=0
    )

    return stacked_image


# ============================================================
# 6. LOAD AND CONVERT REFERENCE MASK
# ============================================================

def load_binary_mask(city, label_root):

    mask_folder = label_root / city / "cm"

    mask_files = list(
        mask_folder.glob("*-cm.tif")
    )

    if len(mask_files) != 1:
        raise ValueError(
            f"{city}: expected exactly one TIFF mask, "
            f"found {len(mask_files)}"
        )

    mask_path = mask_files[0]

    with rasterio.open(mask_path) as src:
        original_mask = src.read(1)

    unique_values = set(
        np.unique(original_mask).tolist()
    )

    # Verified OSCD TIFF convention:
    # 1 = unchanged
    # 2 = changed

    if unique_values != {1, 2}:
        raise ValueError(
            f"Unexpected mask classes in {city}: "
            f"{sorted(unique_values)}"
        )

    binary_mask = (
        original_mask == 2
    ).astype(np.uint8)

    return binary_mask


# ============================================================
# 7. PROCESS ONE CITY
# ============================================================

def process_city(city, split_name, label_root):

    print("\n" + "=" * 70)
    print(f"CITY: {city.upper()} | SPLIT: {split_name}")
    print("=" * 70)

    # Load earlier image
    earlier = load_image_date(
        city,
        DATE_FOLDERS["earlier"]
    )

    # Load later image
    later = load_image_date(
        city,
        DATE_FOLDERS["later"]
    )

    print("Earlier image shape:", earlier.shape)
    print("Later image shape:  ", later.shape)

    # Verify image dimensions
    if earlier.shape != later.shape:
        raise ValueError(
            f"Earlier/later image mismatch in {city}"
        )

    # Load ground-truth mask
    mask = load_binary_mask(
        city,
        label_root
    )

    print("Mask shape:", mask.shape)

    # Verify spatial dimensions
    if mask.shape != earlier.shape[1:]:
        raise ValueError(
            f"Mask/image dimension mismatch in {city}"
        )

    # Stack dates
    # Shape: (2, 13, height, width)
    image_pair = np.stack(
        [earlier, later],
        axis=0
    )

    # Ensure expected data type
    image_pair = image_pair.astype(
        np.uint16,
        copy=False
    )

    # Calculate class distribution
    unchanged_pixels = int(
        np.count_nonzero(mask == 0)
    )

    changed_pixels = int(
        np.count_nonzero(mask == 1)
    )

    total_pixels = int(mask.size)

    changed_percentage = (
        changed_pixels / total_pixels
    ) * 100

    # Output folder
    city_output = OUTPUT_ROOT / city
    city_output.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save image pair
    np.save(
        city_output / "image_pair.npy",
        image_pair
    )

    # Save binary mask
    np.save(
        city_output / "binary_mask.npy",
        mask
    )

    print("\nSaved image pair:")
    print("Shape:", image_pair.shape)
    print("Data type:", image_pair.dtype)

    print("\nSaved binary mask:")
    print("Shape:", mask.shape)
    print("Data type:", mask.dtype)

    print("\nClass distribution:")
    print(
        f"Unchanged: {unchanged_pixels:,} "
        f"({100 - changed_percentage:.4f}%)"
    )
    print(
        f"Changed: {changed_pixels:,} "
        f"({changed_percentage:.4f}%)"
    )

    return {
        "city": city,
        "split": split_name,
        "height": mask.shape[0],
        "width": mask.shape[1],
        "image_shape": str(image_pair.shape),
        "image_dtype": str(image_pair.dtype),
        "mask_dtype": str(mask.dtype),
        "total_pixels": total_pixels,
        "unchanged_pixels": unchanged_pixels,
        "changed_pixels": changed_pixels,
        "changed_percentage": round(
            changed_percentage, 4
        ),
        "status": "PASS"
    }


# ============================================================
# 8. PROCESS ALL 24 CITIES
# ============================================================

def main():

    all_rows = []

    train_cities = read_city_list(
        SPLITS["TRAIN"]["image_split_file"]
    )

    test_cities = read_city_list(
        SPLITS["TEST"]["image_split_file"]
    )

    if set(train_cities) & set(test_cities):
        raise ValueError(
            "Training and testing city lists overlap!"
        )

    print("=" * 70)
    print("EARTHLENS - OSCD PREPROCESSING PIPELINE")
    print("=" * 70)

    print("Training cities:", len(train_cities))
    print("Testing cities:", len(test_cities))
    print("Total cities:", len(train_cities) + len(test_cities))

    for split_name, split_config in SPLITS.items():

        cities = read_city_list(
            split_config["image_split_file"]
        )

        label_root = split_config["label_root"]

        for city in cities:

            row = process_city(
                city,
                split_name,
                label_root
            )

            all_rows.append(row)

    # ========================================================
    # 9. SAVE PREPROCESSING CSV REPORT
    # ========================================================

    csv_path = (
        OUTPUT_ROOT / "validation_summary.csv"
    )

    fieldnames = list(all_rows[0].keys())

    with open(
        csv_path,
        "w",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(all_rows)

    # ========================================================
    # 10. SAVE METADATA
    # ========================================================

    metadata = {
        "dataset": "OSCD",
        "total_cities": len(all_rows),
        "training_cities": len(train_cities),
        "testing_cities": len(test_cities),
        "bands": BANDS,
        "band_count": len(BANDS),
        "date_folders": DATE_FOLDERS,
        "image_array_layout": [
            "date",
            "band",
            "height",
            "width"
        ],
        "image_dtype": "uint16",
        "mask_dtype": "uint8",
        "mask_mapping": {
            "1": "unchanged -> 0",
            "2": "changed -> 1"
        },
        "normalization": "not applied",
        "resizing": "not applied",
        "cloud_shadow_removal": "not applied",
        "output_directory": str(OUTPUT_ROOT)
    }

    metadata_path = (
        OUTPUT_ROOT / "preprocessing_metadata.json"
    )

    with open(metadata_path, "w") as file:
        json.dump(
            metadata,
            file,
            indent=4
        )

    # ========================================================
    # 11. FINAL SUMMARY
    # ========================================================

    print("\n" + "=" * 70)
    print("PREPROCESSING COMPLETED")
    print("=" * 70)

    print("Cities processed:", len(all_rows))
    print(
        "Training cities:",
        sum(row["split"] == "TRAIN" for row in all_rows)
    )
    print(
        "Testing cities:",
        sum(row["split"] == "TEST" for row in all_rows)
    )

    print("\nCSV report:")
    print(csv_path)

    print("\nMetadata:")
    print(metadata_path)

    print("\nOutput directory:")
    print(OUTPUT_ROOT)

    print("\nOriginal satellite images were not modified.")


if __name__ == "__main__":
    main()
