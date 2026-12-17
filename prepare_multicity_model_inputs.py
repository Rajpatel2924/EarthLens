import json
from pathlib import Path

import numpy as np

ROOT = Path("datasets/OSCD/processed")
PREPARED = ROOT / "prepared"
OUTPUT = ROOT / "model_inputs"

TRAIN_CITIES = [
    "aguasclaras",
    "bercy",
    "bordeaux",
    "nantes",
    "saclay_e",
    "abudhabi",
    "cupertino",
    "pisa",
    "beihai",
    "hongkong",
    "beirut",
    "mumbai",
    "rennes",
]

VAL_CITIES = ["paris"]

TEST_CITIES = [
    "brasilia",
    "montpellier",
    "norcia",
    "rio",
    "saclay_w",
    "valencia",
    "dubai",
    "lasvegas",
    "milano",
    "chongqing",
]

BAND_NAMES = [
    "B01", "B02", "B03", "B04", "B05",
    "B06", "B07", "B08", "B8A", "B09",
    "B10", "B11", "B12"
]

CHANNEL_NAMES = BAND_NAMES + ["NDVI", "NDWI", "NDBI"]

RNG = np.random.default_rng(42)
SAMPLE_SIZE = 50000
EPSILON = 1e-6


def load_city(city):
    folder = PREPARED / city

    image_path = folder / "image_pair.npy"
    mask_path = folder / "binary_mask.npy"

    if not image_path.exists() or not mask_path.exists():
        raise FileNotFoundError(
            f"Missing image_pair.npy or binary_mask.npy for {city}"
        )

    images = np.load(image_path)
    mask = np.load(mask_path)

    if images.ndim != 4 or images.shape[:2] != (2, 13):
        raise ValueError(
            f"{city}: unexpected image shape {images.shape}"
        )

    if mask.shape != images.shape[-2:]:
        raise ValueError(
            f"{city}: image/mask shape mismatch"
        )

    if not np.isin(mask, [0, 1]).all():
        raise ValueError(
            f"{city}: mask must contain only 0 and 1"
        )

    return images, mask


def calculate_training_statistics():
    print("\nCalculating training-only normalization statistics...")

    samples = [[] for _ in range(13)]

    for city in TRAIN_CITIES:
        images, _ = load_city(city)

        height, width = images.shape[-2:]
        total_pixels = height * width
        count = min(SAMPLE_SIZE, total_pixels)

        for date in range(2):
            indices = RNG.choice(
                total_pixels,
                size=count,
                replace=False
            )

            for band in range(13):
                values = images[date, band].reshape(-1)[indices]
                samples[band].append(values.astype(np.float32))

        print(f"Statistics sampled: {city}")

    p2 = np.zeros(13, dtype=np.float32)
    p98 = np.zeros(13, dtype=np.float32)

    for band in range(13):
        values = np.concatenate(samples[band])

        p2[band] = np.percentile(values, 2)
        p98[band] = np.percentile(values, 98)

        if p98[band] <= p2[band]:
            raise ValueError(
                f"Invalid normalization range for {BAND_NAMES[band]}"
            )

        print(
            f"{BAND_NAMES[band]}: "
            f"p2={p2[band]:.2f}, "
            f"p98={p98[band]:.2f}"
        )

    return p2, p98



def calculate_indices(images):
    all_indices = []
    all_validity = []

    for date in range(2):
        # Zero-based band positions
        green = images[date, 2].astype(np.float32)  # B03
        red = images[date, 3].astype(np.float32)    # B04
        nir = images[date, 7].astype(np.float32)    # B08
        swir = images[date, 11].astype(np.float32)  # B11

        pairs = [
            (nir, red),    # NDVI
            (green, nir),  # NDWI
            (swir, nir),   # NDBI
        ]

        date_indices = []
        date_validity = []

        for a, b in pairs:
            denominator = a + b
            numerator = a - b

            # Conservative source-observation validity rule:
            # both source bands must be finite and positive.
            valid = (
                np.isfinite(a)
                & np.isfinite(b)
                & (a > 0)
                & (b > 0)
                & (np.abs(denominator) > EPSILON)
            )

            index = np.zeros_like(denominator, dtype=np.float32)

            np.divide(
                numerator,
                denominator,
                out=index,
                where=valid
            )

            index = np.clip(index, -1.0, 1.0)

            date_indices.append(index)
            date_validity.append(valid)

        all_indices.append(np.stack(date_indices))
        all_validity.append(np.stack(date_validity))

    return (
        np.stack(all_indices).astype(np.float32),
        np.stack(all_validity).astype(bool)
    )



def prepare_city(city, p2, p98, split):
    print(f"\nPreparing {city.upper()} ({split})")

    images, mask = load_city(city)

    # Normalize 13 spectral bands using training statistics.
    normalized_bands = (
        images.astype(np.float32) - p2[None, :, None, None]
    ) / (
        p98[None, :, None, None]
        - p2[None, :, None, None]
    )

    normalized_bands = np.clip(
        normalized_bands, 0.0, 1.0
    )

    # Calculate three spectral indices per date.
    indices, validity = calculate_indices(images)

    # Final input: 13 bands + 3 indices.
    X = np.concatenate(
        [normalized_bands, indices],
        axis=1
    ).astype(np.float32)

    y = mask.astype(np.uint8)

    if not np.isfinite(X).all():
        raise ValueError(f"{city}: non-finite features found")

    output_folder = OUTPUT / city
    output_folder.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        output_folder / f"{city}_model_dataset.npz",
        X=X,
        y=y,
        channel_names=np.array(CHANNEL_NAMES),
        index_validity=validity,
        band_p2=p2,
        band_p98=p98
    )

    metadata = {
        "city": city,
        "split": split,
        "input_shape": list(X.shape),
        "label_shape": list(y.shape),
        "channels": CHANNEL_NAMES,
        "changed_pixels": int(y.sum()),
        "unchanged_pixels": int((y == 0).sum()),
        "change_percentage": float(y.mean() * 100),
        "normalization_source": "13 official training cities",
        "index_formulas": {
            "NDVI": "(B08-B04)/(B08+B04)",
            "NDWI": "(B03-B08)/(B03+B08)",
            "NDBI": "(B11-B08)/(B11+B08)"
        }
    }

    with open(output_folder / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=4)

    print("Input shape:", X.shape)
    print("Label shape:", y.shape)
    print("Changed pixels:", int(y.sum()))
    print("Saved:", output_folder)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("EARTHLENS - MULTI-CITY MODEL INPUT PREPARATION")
    print("=" * 65)

    all_cities = TRAIN_CITIES + VAL_CITIES + TEST_CITIES

    missing = [
        city for city in all_cities
        if not (PREPARED / city / "image_pair.npy").exists()
        or not (PREPARED / city / "binary_mask.npy").exists()
    ]

    if missing:
        raise FileNotFoundError(
            f"Missing prepared city data: {missing}"
        )

    p2, p98 = calculate_training_statistics()

    for city in TRAIN_CITIES:
        prepare_city(city, p2, p98, "train")

    for city in VAL_CITIES:
        prepare_city(city, p2, p98, "validation")

    for city in TEST_CITIES:
        prepare_city(city, p2, p98, "test")

    np.savez(
        OUTPUT / "training_normalization_stats.npz",
        band_p2=p2,
        band_p98=p98,
        band_names=np.array(BAND_NAMES)
    )

    split_info = {
        "train": TRAIN_CITIES,
        "validation": VAL_CITIES,
        "test": TEST_CITIES,
        "seed": 42
    }

    with open(OUTPUT / "split_manifest.json", "w") as f:
        json.dump(split_info, f, indent=4)

    print("\n" + "=" * 65)
    print("ALL CITY DATASETS PREPARED SUCCESSFULLY")
    print("=" * 65)
    print("Training cities:", len(TRAIN_CITIES))
    print("Validation cities:", len(VAL_CITIES))
    print("Test cities:", len(TEST_CITIES))
    print("Output:", OUTPUT)


if __name__ == "__main__":
    main()
