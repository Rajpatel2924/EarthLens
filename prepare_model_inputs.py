
import json
import numpy as np
import rasterio
from pathlib import Path

# =========================================================
# 1. PATHS AND CONFIGURATION
# =========================================================

ROOT = Path.home() / "EarthLens" / "datasets" / "OSCD"

IMAGE_ROOT = (
    ROOT / "images" /
    "Onera Satellite Change Detection dataset - Images"
)

CITY = "paris"

FEATURE_ROOT = (
    ROOT / "processed" / CITY / "spectral_features"
)

MASK_PATH = (
    ROOT / "processed" / CITY /
    f"{CITY}_binary_mask.npy"
)

OUTPUT = (
    ROOT / "processed" / CITY /
    "model_inputs"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

DATES = {
    "Earlier": "imgs_1_rect",
    "Later": "imgs_2_rect"
}

BANDS = [
    "B01", "B02", "B03", "B04",
    "B05", "B06", "B07", "B08",
    "B8A", "B09", "B10", "B11", "B12"
]

INDICES = ["NDVI", "NDWI", "NDBI"]

EPSILON = 1e-8


# =========================================================
# 2. LOAD ORIGINAL SPECTRAL BANDS
# =========================================================

def load_band(folder, band_name):

    path = folder / f"{band_name}.tif"

    if not path.exists():
        raise FileNotFoundError(path)

    with rasterio.open(path) as src:
        image = src.read(1).astype(np.float32)

    return image


def load_date_bands(date_folder):

    folder = IMAGE_ROOT / CITY / date_folder

    arrays = []

    for band in BANDS:

        image = load_band(folder, band)

        arrays.append(image)

    shapes = {image.shape for image in arrays}

    if len(shapes) != 1:
        raise ValueError(
            f"Band dimensions do not match: {folder}"
        )

    return np.stack(arrays, axis=0)


# =========================================================
# 3. LOAD EXTRACTED SPECTRAL INDICES
# =========================================================

def load_indices(date_name):

    arrays = []

    for index_name in INDICES:

        path = (
            FEATURE_ROOT /
            f"{date_name.lower()}_{index_name.lower()}.npy"
        )

        if not path.exists():
            raise FileNotFoundError(path)

        image = np.load(path).astype(np.float32)

        arrays.append(image)

    return np.stack(arrays, axis=0)


# =========================================================
# 4. NORMALIZE BANDS USING BOTH DATES
# =========================================================

def normalize_band_pair(earlier, later):

    earlier_normalized = np.zeros_like(
        earlier, dtype=np.float32
    )

    later_normalized = np.zeros_like(
        later, dtype=np.float32
    )

    lower_values = []
    upper_values = []

    for channel in range(len(BANDS)):

        first = earlier[channel]
        second = later[channel]

        combined = np.concatenate([
            first[np.isfinite(first)],
            second[np.isfinite(second)]
        ])

        if combined.size == 0:
            raise ValueError(
                f"No valid values for {BANDS[channel]}"
            )

        low = np.percentile(combined, 2)
        high = np.percentile(combined, 98)

        if high - low < EPSILON:
            raise ValueError(
                f"Insufficient variation in {BANDS[channel]}"
            )

        first_valid = np.isfinite(first)
        second_valid = np.isfinite(second)

        first_scaled = np.zeros_like(first)
        second_scaled = np.zeros_like(second)

        first_scaled[first_valid] = np.clip(
            (first[first_valid] - low) / (high - low),
            0, 1
        )

        second_scaled[second_valid] = np.clip(
            (second[second_valid] - low) / (high - low),
            0, 1
        )

        earlier_normalized[channel] = first_scaled
        later_normalized[channel] = second_scaled

        lower_values.append(low)
        upper_values.append(high)

        print(
            f"{BANDS[channel]}: "
            f"p2={low:.2f}, p98={high:.2f}"
        )

    return (
        earlier_normalized,
        later_normalized,
        np.array(lower_values),
        np.array(upper_values)
    )


# =========================================================
# 5. PREPARE INDEX CHANNELS AND VALIDITY
# =========================================================

def prepare_indices(index_array):

    validity = np.isfinite(index_array)

    # Keep indices in their signed [-1, 1] range.
    cleaned = np.nan_to_num(
        index_array,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    cleaned = np.clip(cleaned, -1, 1)

    return cleaned.astype(np.float32), validity


# =========================================================
# 6. LOAD BOTH DATES
# =========================================================

print("=" * 65)
print("EARTHLENS - MODEL INPUT PREPARATION")
print("=" * 65)

earlier_bands = load_date_bands(DATES["Earlier"])
later_bands = load_date_bands(DATES["Later"])

earlier_indices = load_indices("Earlier")
later_indices = load_indices("Later")

print("\nEarlier bands:", earlier_bands.shape)
print("Later bands:", later_bands.shape)

print("Earlier indices:", earlier_indices.shape)
print("Later indices:", later_indices.shape)


# =========================================================
# 7. NORMALIZE SPECTRAL BANDS
# =========================================================

print("\nNORMALIZING SPECTRAL BANDS")

earlier_bands, later_bands, p2, p98 = (
    normalize_band_pair(
        earlier_bands,
        later_bands
    )
)


# =========================================================
# 8. PREPARE INDEX ARRAYS
# =========================================================

earlier_indices, earlier_validity = (
    prepare_indices(earlier_indices)
)

later_indices, later_validity = (
    prepare_indices(later_indices)
)

print("\nEarlier index validity:")

for i, name in enumerate(INDICES):
    print(
        name,
        np.count_nonzero(earlier_validity[i]),
        "valid pixels"
    )

print("\nLater index validity:")

for i, name in enumerate(INDICES):
    print(
        name,
        np.count_nonzero(later_validity[i]),
        "valid pixels"
    )


# =========================================================
# 9. COMBINE 13 BANDS + 3 INDICES
# =========================================================

earlier_features = np.concatenate(
    [earlier_bands, earlier_indices],
    axis=0
)

later_features = np.concatenate(
    [later_bands, later_indices],
    axis=0
)

# Shape: (2 dates, 16 channels, height, width)

X = np.stack(
    [earlier_features, later_features],
    axis=0
).astype(np.float32)

channel_names = np.array(
    BANDS + INDICES
)

print("\nCombined feature tensor:", X.shape)


# =========================================================
# 10. LOAD REFERENCE CHANGE MASK
# =========================================================

if not MASK_PATH.exists():
    raise FileNotFoundError(MASK_PATH)

y = np.load(MASK_PATH).astype(np.uint8)

if y.shape != X.shape[2:]:
    raise ValueError(
        f"Mask shape {y.shape} does not match "
        f"image shape {X.shape[2:]}"
    )

if not np.isin(y, [0, 1]).all():
    raise ValueError(
        "Reference mask must contain only 0 and 1"
    )

print("\nReference mask:", y.shape)
print("Unchanged pixels:", np.count_nonzero(y == 0))
print("Changed pixels:", np.count_nonzero(y == 1))


# =========================================================
# 11. SAVE MODEL INPUTS
# =========================================================

validity = np.stack(
    [earlier_validity, later_validity],
    axis=0
)

np.save(OUTPUT / "X_features.npy", X)
np.save(OUTPUT / "y_reference.npy", y)
np.save(OUTPUT / "index_validity.npy", validity)

np.savez_compressed(
    OUTPUT / "paris_model_dataset.npz",
    X=X,
    y=y,
    channel_names=channel_names,
    index_validity=validity,
    band_p2=p2,
    band_p98=p98
)

metadata = {
    "city": CITY,
    "dates": list(DATES.keys()),
    "bands": BANDS,
    "indices": INDICES,
    "feature_channels": len(channel_names),
    "tensor_shape": list(X.shape),
    "mask_shape": list(y.shape),
    "normalization": (
        "Shared per-band 2nd and 98th percentiles "
        "computed across both dates"
    ),
    "index_scaling": "Clipped to [-1, 1]",
    "invalid_index_handling": (
        "Invalid values replaced with zero; "
        "validity masks saved separately"
    )
}

with open(OUTPUT / "metadata.json", "w") as file:
    json.dump(metadata, file, indent=4)


# =========================================================
# 12. FINAL VALIDATION
# =========================================================

print("\n" + "=" * 65)
print("MODEL INPUT PREPARATION COMPLETED")
print("=" * 65)

print("Feature tensor:", X.shape)
print("Data type:", X.dtype)
print("Label mask:", y.shape)

print(
    "Feature values finite:",
    np.isfinite(X).all()
)

print(
    "Feature minimum:",
    X.min()
)

print(
    "Feature maximum:",
    X.max()
)

print("\nSaved files:")

for file in sorted(OUTPUT.iterdir()):
    print("-", file.name)

print("\nOutput directory:")
print(OUTPUT)

print("\nOriginal satellite images were not modified.")
