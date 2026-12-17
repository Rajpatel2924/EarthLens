
import csv
import numpy as np
import rasterio

from pathlib import Path
from PIL import Image

# ============================================================
# 1. PROJECT CONFIGURATION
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

OUTPUT_DIR = ROOT / "validation_reports"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

REPORT_PATH = OUTPUT_DIR / "oscd_dataset_validation.csv"

BANDS = [
    "B01", "B02", "B03", "B04", "B05",
    "B06", "B07", "B08", "B8A", "B09",
    "B10", "B11", "B12"
]

DATES = {
    "earlier": "imgs_1_rect",
    "later": "imgs_2_rect"
}


# ============================================================
# 2. READ OFFICIAL CITY SPLITS
# ============================================================

def read_city_list(filename):

    path = IMAGE_ROOT / filename

    if not path.exists():
        raise FileNotFoundError(path)

    content = path.read_text().strip()

    return [
        city.strip()
        for city in content.split(",")
        if city.strip()
    ]


train_cities = read_city_list("train.txt")
test_cities = read_city_list("test.txt")
all_cities = read_city_list("all.txt")

print("=" * 75)
print("EARTHLENS - OSCD DATASET VALIDATION")
print("=" * 75)

print("\nOfficial dataset splits:")
print("Training cities:", len(train_cities))
print("Testing cities:", len(test_cities))
print("Total cities:", len(all_cities))

if len(set(all_cities)) != len(all_cities):
    raise ValueError("Duplicate city found in all.txt")

if set(train_cities) & set(test_cities):
    raise ValueError("Train/test city leakage detected")

if set(train_cities) | set(test_cities) != set(all_cities):
    raise ValueError("Train/test lists do not match all.txt")

if len(train_cities) != 14 or len(test_cities) != 10:
    print("\nWARNING: Official split counts differ from expected 14/10.")

print("\nOfficial split consistency: PASSED")


# ============================================================
# 3. IMAGE BAND VALIDATION
# ============================================================

def inspect_image_folder(folder):

    result = {
        "exists": folder.exists(),
        "missing_bands": [],
        "shape_mismatches": [],
        "shapes": {},
        "crs_values": set(),
        "valid_files": 0
    }

    if not folder.exists():
        result["missing_bands"] = BANDS.copy()
        return result

    for band in BANDS:

        file_path = folder / f"{band}.tif"

        if not file_path.exists():
            result["missing_bands"].append(band)
            continue

        try:
            with rasterio.open(file_path) as src:

                shape = (src.height, src.width)

                result["shapes"][band] = shape
                result["crs_values"].add(
                    str(src.crs) if src.crs else "None"
                )

                result["valid_files"] += 1

        except Exception as error:

            result["shape_mismatches"].append(
                f"{band}: READ ERROR - {error}"
            )

    unique_shapes = set(result["shapes"].values())

    if len(unique_shapes) > 1:
        result["shape_mismatches"].append(
            "Band dimensions differ"
        )

    result["image_shape"] = (
        next(iter(unique_shapes))
        if len(unique_shapes) == 1
        else None
    )

    return result


# ============================================================
# 4. REFERENCE MASK DISCOVERY
# ============================================================

def find_mask_files(city, split):

    label_root = (
        TRAIN_LABEL_ROOT
        if split == "train"
        else TEST_LABEL_ROOT
    )

    city_folder = label_root / city / "cm"

    if not city_folder.exists():
        return []

    extensions = {".tif", ".tiff", ".png"}

    candidates = [
        path for path in city_folder.rglob("*")
        if path.is_file()
        and path.suffix.lower() in extensions
    ]

    # Prefer TIFF because it may retain the original
    # numerical mask values.

    candidates.sort(
        key=lambda path: (
            0 if path.suffix.lower() in {".tif", ".tiff"}
            else 1,
            path.name
        )
    )

    return candidates


# ============================================================
# 5. REFERENCE MASK VALIDATION
# ============================================================

def inspect_mask(mask_path):

    if mask_path.suffix.lower() in {".tif", ".tiff"}:

        with rasterio.open(mask_path) as src:

            mask = src.read(1)

            shape = (src.height, src.width)

    else:

        with Image.open(mask_path) as image:

            mask = np.asarray(image)

            shape = mask.shape[:2]

    unique_values = np.unique(mask)

    return {
        "shape": shape,
        "unique_values": unique_values.tolist(),
        "dtype": str(mask.dtype),
        "pixel_count": int(shape[0] * shape[1])
    }


# ============================================================
# 6. PROCESS ALL CITIES
# ============================================================

rows = []

summary = {
    "passed": 0,
    "warnings": 0,
    "failed": 0
}

for index, city in enumerate(all_cities, start=1):

    split = (
        "train" if city in train_cities
        else "test"
    )

    print("\n" + "=" * 75)
    print(f"[{index}/{len(all_cities)}] CITY: {city.upper()}")
    print("Split:", split.upper())
    print("=" * 75)

    city_folder = IMAGE_ROOT / city

    date_results = {}

    for date_name, folder_name in DATES.items():

        folder = city_folder / folder_name

        result = inspect_image_folder(folder)

        date_results[date_name] = result

        print(f"\n{date_name.upper()} IMAGE")

        print("Folder exists:", result["exists"])
        print("Available bands:", result["valid_files"])
        print("Missing bands:", result["missing_bands"])
        print("Image shape:", result.get("image_shape"))
        print("CRS values:", sorted(result["crs_values"]))

        if result["shape_mismatches"]:
            print("Band problems:", result["shape_mismatches"])

    # --------------------------------------------------------
    # Compare earlier and later image dimensions
    # --------------------------------------------------------

    earlier_shape = date_results["earlier"].get("image_shape")
    later_shape = date_results["later"].get("image_shape")

    dates_match = (
        earlier_shape is not None
        and later_shape is not None
        and earlier_shape == later_shape
    )

    print("\nDate dimensions match:", dates_match)

    # --------------------------------------------------------
    # Find and inspect reference masks
    # --------------------------------------------------------

    mask_files = find_mask_files(city, split)

    print("\nReference mask files:", len(mask_files))

    mask_results = []

    for mask_path in mask_files:

        try:

            mask_info = inspect_mask(mask_path)

            matches_image = (
                earlier_shape is not None
                and mask_info["shape"] == earlier_shape
            )

            mask_results.append({
                "path": str(mask_path),
                "shape": mask_info["shape"],
                "values": mask_info["unique_values"],
                "matches_image": matches_image
            })

            print("\nMask:", mask_path.name)
            print("Shape:", mask_info["shape"])
            print("Unique values:", mask_info["unique_values"])
            print("Data type:", mask_info["dtype"])
            print("Matches image:", matches_image)

        except Exception as error:

            print("MASK READ ERROR:", mask_path, error)

            mask_results.append({
                "path": str(mask_path),
                "shape": None,
                "values": None,
                "matches_image": False
            })

    # --------------------------------------------------------
    # Determine city validation status
    # --------------------------------------------------------

    image_ok = all(
        result["exists"]
        and not result["missing_bands"]
        and not result["shape_mismatches"]
        and result.get("image_shape") is not None
        for result in date_results.values()
    )

    mask_ok = (
        len(mask_results) > 0
        and all(item["matches_image"] for item in mask_results)
    )

    city_ok = image_ok and dates_match and mask_ok

    if city_ok:
        status = "PASS"
        summary["passed"] += 1

    elif image_ok and dates_match:
        status = "WARNING"
        summary["warnings"] += 1

    else:
        status = "FAIL"
        summary["failed"] += 1

    print("\nCITY VALIDATION STATUS:", status)

    rows.append({
        "city": city,
        "split": split,
        "earlier_shape": earlier_shape,
        "later_shape": later_shape,
        "earlier_bands": date_results["earlier"]["valid_files"],
        "later_bands": date_results["later"]["valid_files"],
        "earlier_missing": ",".join(
            date_results["earlier"]["missing_bands"]
        ),
        "later_missing": ",".join(
            date_results["later"]["missing_bands"]
        ),
        "dates_match": dates_match,
        "mask_count": len(mask_results),
        "mask_shapes_match": mask_ok,
        "status": status
    })


# ============================================================
# 7. SAVE CSV REPORT
# ============================================================

fieldnames = [
    "city",
    "split",
    "earlier_shape",
    "later_shape",
    "earlier_bands",
    "later_bands",
    "earlier_missing",
    "later_missing",
    "dates_match",
    "mask_count",
    "mask_shapes_match",
    "status"
]

with open(REPORT_PATH, "w", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(rows)


# ============================================================
# 8. FINAL SUMMARY
# ============================================================

print("\n\n" + "=" * 75)
print("OSCD DATASET VALIDATION SUMMARY")
print("=" * 75)

print("Total cities:", len(all_cities))
print("Passed:", summary["passed"])
print("Warnings:", summary["warnings"])
print("Failed:", summary["failed"])

print("\nTraining cities:", len(train_cities))
print("Testing cities:", len(test_cities))

print("\nCSV report saved at:")
print(REPORT_PATH)

print("\nDataset-wide structural validation completed.")
