import numpy as np
from pathlib import Path

ROOT = Path("datasets/OSCD/processed")

cities = [
    "aguasclaras", "bercy", "bordeaux", "nantes",
    "saclay_e", "abudhabi", "cupertino", "pisa",
    "beihai", "hongkong", "beirut", "mumbai",
    "rennes", "paris",
    "brasilia", "montpellier", "norcia", "rio",
    "saclay_w", "valencia", "dubai", "lasvegas",
    "milano", "chongqing"
]

# Zero-based band positions
bands = {
    "B03": 2,
    "B04": 3,
    "B08": 7,
    "B11": 11
}

for city in cities:
    path = ROOT / "prepared" / city / "image_pair.npy"
    images = np.load(path, mmap_mode="r")

    print(f"\n{city.upper()}")

    for date in range(2):
        counts = {}

        for name, index in bands.items():
            counts[name] = int(
                np.count_nonzero(images[date, index] == 0)
            )

        print(f"  Date {date + 1}: {counts}")

# Compare original Paris validity information.
old_path = (
    ROOT / "paris" / "model_inputs" /
    "paris_model_dataset.npz"
)

new_path = (
    ROOT / "model_inputs" / "paris" /
    "paris_model_dataset.npz"
)

if old_path.exists() and new_path.exists():
    with np.load(old_path) as old, np.load(new_path) as new:
        print("\nPARIS VALIDITY COMPARISON")

        print(
            "Original invalid pixels per index:",
            (~old["index_validity"]).sum(axis=(0, 2, 3))
        )

        print(
            "New invalid pixels per index:",
            (~new["index_validity"]).sum(axis=(0, 2, 3))
        )
