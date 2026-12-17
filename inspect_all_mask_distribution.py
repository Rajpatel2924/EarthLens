
import csv
import numpy as np
import rasterio
from pathlib import Path

# =========================================================
# 1. PATH CONFIGURATION
# =========================================================

ROOT = Path.home() / "EarthLens" / "datasets" / "OSCD"

TRAIN_LABEL_ROOT = (
    ROOT / "train_labels" /
    "Onera Satellite Change Detection dataset - Train Labels"
)

TEST_LABEL_ROOT = (
    ROOT / "test_labels" /
    "Onera Satellite Change Detection dataset - Test Labels"
)

REPORT_DIR = ROOT / "validation_reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

SPLITS = {
    "TRAIN": TRAIN_LABEL_ROOT,
    "TEST": TEST_LABEL_ROOT
}

# =========================================================
# 2. READ AND ANALYZE TIFF MASK
# =========================================================

def analyze_mask(mask_path):

    with rasterio.open(mask_path) as src:
        mask = src.read(1)

    unique_values = np.unique(mask)

    # Expected OSCD TIFF classes:
    # 1 = unchanged
    # 2 = changed

    unexpected = [
        int(value)
        for value in unique_values
        if value not in (1, 2)
    ]

    if unexpected:
        raise ValueError(
            f"Unexpected mask values {unexpected} in {mask_path}"
        )

    unchanged = int(np.count_nonzero(mask == 1))
    changed = int(np.count_nonzero(mask == 2))
    total = unchanged + changed

    if total == 0:
        raise ValueError(f"Empty mask: {mask_path}")

    changed_percentage = (changed / total) * 100
    unchanged_percentage = (unchanged / total) * 100

    return {
        "shape": mask.shape,
        "unchanged": unchanged,
        "changed": changed,
        "total": total,
        "unchanged_percentage": unchanged_percentage,
        "changed_percentage": changed_percentage,
        "unique_values": unique_values.tolist()
    }


# =========================================================
# 3. PROCESS ALL TRAINING AND TESTING CITIES
# =========================================================

rows = []

print("=" * 75)
print("EARTHLENS - OSCD GROUND-TRUTH MASK DISTRIBUTION AUDIT")
print("=" * 75)

for split_name, label_root in SPLITS.items():

    print(f"\n{'=' * 75}")
    print(f"{split_name} CITIES")
    print("=" * 75)

    for city_dir in sorted(label_root.iterdir()):

        if not city_dir.is_dir():
            continue

        city = city_dir.name
        cm_dir = city_dir / "cm"

        mask_files = list(cm_dir.glob("*-cm.tif"))

        if len(mask_files) != 1:
            print(f"\n{city}: ERROR - expected one TIFF mask, found {len(mask_files)}")
            continue

        mask_path = mask_files[0]

        try:
            result = analyze_mask(mask_path)

            row = {
                "city": city,
                "split": split_name,
                "height": result["shape"][0],
                "width": result["shape"][1],
                "total_pixels": result["total"],
                "unchanged_pixels": result["unchanged"],
                "changed_pixels": result["changed"],
                "unchanged_percentage": round(
                    result["unchanged_percentage"], 4
                ),
                "changed_percentage": round(
                    result["changed_percentage"], 4
                ),
                "mask_values": str(result["unique_values"])
            }

            rows.append(row)

            print(f"\nCity: {city.upper()}")
            print(f"Mask shape: {result['shape']}")
            print(f"Mask values: {result['unique_values']}")
            print(
                f"Unchanged: {result['unchanged']:,} "
                f"({result['unchanged_percentage']:.4f}%)"
            )
            print(
                f"Changed:   {result['changed']:,} "
                f"({result['changed_percentage']:.4f}%)"
            )

        except Exception as error:
            print(f"\n{city}: ERROR - {error}")


# =========================================================
# 4. SAVE CSV REPORT
# =========================================================

if rows:

    csv_path = REPORT_DIR / "oscd_mask_class_distribution.csv"

    fieldnames = list(rows[0].keys())

    with open(csv_path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(rows)

    print("\n" + "=" * 75)
    print("MASK DISTRIBUTION AUDIT COMPLETED")
    print("=" * 75)

    print("Cities analyzed:", len(rows))
    print("Training cities:", sum(r["split"] == "TRAIN" for r in rows))
    print("Testing cities:", sum(r["split"] == "TEST" for r in rows))
    print("\nCSV report:")
    print(csv_path)

else:
    print("No masks were successfully analyzed.")
