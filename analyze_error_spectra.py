
import os
import numpy as np
import pandas as pd


# ============================================================
# 1. FILE PATHS
# ============================================================

DATA_PATH = (
    "datasets/OSCD/processed/model_inputs/"
    "paris/paris_model_dataset.npz"
)

PROB_PATH = (
    "validation_analysis/paris_probability_map.npy"
)

OUTPUT_PATH = (
    "validation_analysis/spectral_error_analysis.csv"
)

THRESHOLD = 0.95


# ============================================================
# 2. LOAD MODEL INPUTS
# ============================================================

print("=" * 70)
print("EARTHLENS SPECTRAL ERROR ANALYSIS")
print("=" * 70)

with np.load(DATA_PATH) as data:

    # 16 channels:
    # 13 spectral bands + 3 spectral indices
    X = data["X"].astype(np.float32)

    # 3 separate validity channels
    validity = data["index_validity"].astype(np.float32)

    # Ground truth mask
    y = data["y"].astype(bool)


# Load predicted probability map
prob = np.load(PROB_PATH)

print("\nLoaded data:")
print("Feature shape:", X.shape)
print("Validity shape:", validity.shape)
print("Ground truth shape:", y.shape)
print("Probability map shape:", prob.shape)


# ============================================================
# 3. VALIDATE INPUT SHAPES
# ============================================================

assert X.shape == (2, 16, *y.shape), (
    f"Unexpected feature shape: {X.shape}"
)

assert validity.shape == (2, 3, *y.shape), (
    f"Unexpected validity shape: {validity.shape}"
)

assert prob.shape == y.shape, (
    "Probability map and ground truth dimensions do not match"
)

assert np.isfinite(X).all()
assert np.isfinite(validity).all()
assert np.isfinite(prob).all()

print("\nInput validation: PASS")


# ============================================================
# 4. GENERATE BINARY PREDICTIONS
# ============================================================

pred = prob >= THRESHOLD

# Pixel categories
tp = pred & y
fp = pred & ~y
fn = ~pred & y
tn = ~pred & ~y

groups = {
    "True Positive": tp,
    "False Positive": fp,
    "False Negative": fn,
    "True Negative": tn
}


# ============================================================
# 5. DEFINE CHANNEL NAMES
# ============================================================

# X contains only 16 channels.

channel_names = [
    "B01", "B02", "B03", "B04",
    "B05", "B06", "B07", "B08",
    "B8A", "B09", "B10", "B11",
    "B12", "NDVI", "NDWI", "NDBI"
]

# Validity is stored separately.
validity_names = ["NDVI", "NDWI", "NDBI"]


# ============================================================
# 6. ANALYZE EACH PIXEL CATEGORY
# ============================================================

rows = []

print("\n" + "=" * 70)
print("PIXEL CATEGORY COUNTS")
print("=" * 70)

for group_name, mask in groups.items():

    count = int(mask.sum())

    print(f"{group_name}: {count} pixels")

    if count == 0:
        print("Skipping empty group.")
        continue

    row = {
        "Group": group_name,
        "Pixel_Count": count
    }

    # --------------------------------------------------------
    # A. Spectral bands and indices
    # --------------------------------------------------------

    for channel_index, channel_name in enumerate(channel_names):

        date1 = X[0, channel_index][mask]
        date2 = X[1, channel_index][mask]

        difference = date2 - date1

        row[f"{channel_name}_Date1_Mean"] = float(
            np.mean(date1)
        )

        row[f"{channel_name}_Date2_Mean"] = float(
            np.mean(date2)
        )

        row[f"{channel_name}_AbsDiff_Mean"] = float(
            np.mean(np.abs(difference))
        )

    # --------------------------------------------------------
    # B. Index validity information
    # --------------------------------------------------------

    for index, name in enumerate(validity_names):

        valid_date1 = validity[0, index][mask]
        valid_date2 = validity[1, index][mask]

        row[f"{name}_Invalid_Date1"] = int(
            np.sum(valid_date1 == 0)
        )

        row[f"{name}_Invalid_Date2"] = int(
            np.sum(valid_date2 == 0)
        )

        row[f"{name}_Valid_Date1"] = int(
            np.sum(valid_date1 == 1)
        )

        row[f"{name}_Valid_Date2"] = int(
            np.sum(valid_date2 == 1)
        )

    rows.append(row)


# ============================================================
# 7. CREATE DATAFRAME
# ============================================================

df = pd.DataFrame(rows)


# ============================================================
# 8. SAVE COMPLETE ANALYSIS
# ============================================================

os.makedirs(
    os.path.dirname(OUTPUT_PATH),
    exist_ok=True
)

df.to_csv(
    OUTPUT_PATH,
    index=False
)


# ============================================================
# 9. DISPLAY SELECTED SPECTRAL DIFFERENCES
# ============================================================

print("\n" + "=" * 90)
print("MEAN ABSOLUTE SPECTRAL DIFFERENCES")
print("=" * 90)

selected_columns = [
    "Group",
    "Pixel_Count",
    "B02_AbsDiff_Mean",
    "B03_AbsDiff_Mean",
    "B04_AbsDiff_Mean",
    "B08_AbsDiff_Mean",
    "B11_AbsDiff_Mean",
    "NDVI_AbsDiff_Mean",
    "NDWI_AbsDiff_Mean",
    "NDBI_AbsDiff_Mean"
]

print(
    df[selected_columns].to_string(
        index=False,
        float_format=lambda value: f"{value:.4f}"
    )
)


# ============================================================
# 10. DISPLAY VALIDITY SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("INVALID INDEX PIXELS")
print("=" * 70)

validity_columns = [
    "Group",
    "NDVI_Invalid_Date1",
    "NDVI_Invalid_Date2",
    "NDWI_Invalid_Date1",
    "NDWI_Invalid_Date2",
    "NDBI_Invalid_Date1",
    "NDBI_Invalid_Date2"
]

print(
    df[validity_columns].to_string(index=False)
)


# ============================================================
# 11. COMPLETION
# ============================================================

print("\n" + "=" * 70)
print("SPECTRAL ERROR ANALYSIS COMPLETED")
print("=" * 70)

print("Threshold:", THRESHOLD)
print("CSV saved:", OUTPUT_PATH)
print("Total analyzed groups:", len(rows))
