import json
from pathlib import Path

import numpy as np

ROOT = Path("datasets/OSCD/processed/model_inputs")

with open(ROOT / "split_manifest.json") as f:
    splits = json.load(f)

stats = np.load(ROOT / "training_normalization_stats.npz")
p2 = stats["band_p2"]
p98 = stats["band_p98"]

expected = {
    "train": 13,
    "validation": 1,
    "test": 10
}

print("=" * 65)
print("EARTHLENS MULTI-CITY DATASET AUDIT")
print("=" * 65)

total_cities = 0
total_pixels = 0
total_changed = 0

for split, cities in splits.items():
    if split == "seed":
        continue

    print(f"\n{split.upper()}")

    assert len(cities) == expected[split]

    for city in cities:
        path = ROOT / city / f"{city}_model_dataset.npz"

        assert path.exists(), f"Missing dataset: {city}"

        with np.load(path) as data:
            X = data["X"]
            y = data["y"]
            validity = data["index_validity"]

            assert X.ndim == 4
            assert X.shape[:2] == (2, 16)
            assert y.shape == X.shape[-2:]
            assert validity.shape == (2, 3, *y.shape)

            assert np.isfinite(X).all()
            assert np.isin(y, [0, 1]).all()

            assert np.array_equal(data["band_p2"], p2)
            assert np.array_equal(data["band_p98"], p98)

            assert data["channel_names"].shape == (16,)

            changed = int(y.sum())
            pixels = y.size

            total_changed += changed
            total_pixels += pixels
            total_cities += 1

            print(
                f"PASS | {city:14s} | "
                f"Shape: {X.shape} | "
                f"Changed: {changed} | "
                f"Valid indices: {validity.mean() * 100:.2f}%"
            )

print("\n" + "=" * 65)
print("AUDIT SUMMARY")
print("=" * 65)

print("Total cities:", total_cities)
print("Total pixels:", total_pixels)
print("Changed pixels:", total_changed)
print("Overall change percentage:",
      round(total_changed / total_pixels * 100, 4))

print("\nAll structural and normalization checks passed.")
