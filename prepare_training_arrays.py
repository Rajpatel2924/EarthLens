
import os
import json
import numpy as np

ROOT = "datasets/OSCD/processed/model_inputs"
OUTPUT = "datasets/OSCD/processed/training_arrays"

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
    "rennes"
]

VALIDITY_NAMES = [
    "NDVI_valid",
    "NDWI_valid",
    "NDBI_valid"
]


def prepare_city(city):
    source = os.path.join(
        ROOT, city, f"{city}_model_dataset.npz"
    )

    output_dir = os.path.join(OUTPUT, city)
    os.makedirs(output_dir, exist_ok=True)

    if not os.path.exists(source):
        raise FileNotFoundError(source)

    print(f"\nPreparing: {city}")

    with np.load(source) as data:
        X = data["X"]
        validity = data["index_validity"]
        y = data["y"]

        expected_shape = (
            2, 16, X.shape[2], X.shape[3]
        )

        assert X.shape == expected_shape
        assert validity.shape == (
            2, 3, X.shape[2], X.shape[3]
        )
        assert y.shape == X.shape[2:]

        height, width = y.shape

        # Create disk-backed 19-channel array.
        X_path = os.path.join(output_dir, "X.npy")

        X_final = np.lib.format.open_memmap(
            X_path,
            mode="w+",
            dtype=np.float32,
            shape=(2, 19, height, width)
        )

        # First 16 channels: original features.
        X_final[:, :16] = X

        # Last 3 channels: validity masks.
        X_final[:, 16:] = validity.astype(np.float32)

        X_final.flush()
        del X_final

        # Save reference labels.
        y_path = os.path.join(output_dir, "y.npy")
        np.save(y_path, y.astype(np.uint8))

        channel_names = (
            data["channel_names"].tolist()
            + VALIDITY_NAMES
        )

        metadata = {
            "city": city,
            "input_shape": [2, 19, height, width],
            "label_shape": [height, width],
            "channel_names": channel_names,
            "patch_size": 128
        }

        metadata_path = os.path.join(
            output_dir, "metadata.json"
        )

        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=4)

    # Verify saved arrays using memory mapping.
    X_check = np.load(X_path, mmap_mode="r")
    y_check = np.load(y_path, mmap_mode="r")

    assert X_check.shape == (2, 19, height, width)
    assert y_check.shape == (height, width)

    print("Input:", X_check.shape)
    print("Labels:", y_check.shape)
    print("Changed pixels:", int(y_check.sum()))
    print("PASS:", city)

    del X_check, y_check


def main():
    os.makedirs(OUTPUT, exist_ok=True)

    for city in TRAIN_CITIES:
        prepare_city(city)

    print("\n" + "=" * 55)
    print("ALL TRAINING ARRAYS PREPARED SUCCESSFULLY")
    print("=" * 55)


if __name__ == "__main__":
    main()
