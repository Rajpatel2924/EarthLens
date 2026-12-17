
import numpy as np
from pathlib import Path

ROOT = (
    Path.home()
    / "EarthLens"
    / "datasets"
    / "OSCD"
    / "processed"
    / "prepared"
)

cities = [
    "aguasclaras", "bercy", "bordeaux", "nantes",
    "paris", "rennes", "saclay_e", "abudhabi",
    "cupertino", "pisa", "beihai", "hongkong",
    "beirut", "mumbai", "brasilia", "montpellier",
    "norcia", "rio", "saclay_w", "valencia",
    "dubai", "lasvegas", "milano", "chongqing"
]

passed = 0
failed = 0
total_changed = 0
total_pixels = 0

print("=" * 65)
print("EARTHLENS - PROCESSED DATA VALIDATION")
print("=" * 65)

for city in cities:
    folder = ROOT / city

    try:
        images = np.load(
            folder / "image_pair.npy",
            allow_pickle=False
        )

        mask = np.load(
            folder / "binary_mask.npy",
            allow_pickle=False
        )

        assert images.shape[:2] == (2, 13), images.shape
        assert images.ndim == 4
        assert images.dtype == np.uint16

        assert mask.ndim == 2
        assert mask.dtype == np.uint8
        assert images.shape[2:] == mask.shape

        assert set(np.unique(mask).tolist()) == {0, 1}
        assert np.isfinite(images).all()

        changed = int(np.sum(mask == 1))
        pixels = int(mask.size)

        total_changed += changed
        total_pixels += pixels

        passed += 1

        print(
            f"PASS | {city.upper():12} | "
            f"Shape: {images.shape} | "
            f"Changed: {100 * changed / pixels:.4f}%"
        )

    except Exception as error:
        failed += 1
        print(f"FAIL | {city.upper()} | {error}")

print("\n" + "=" * 65)
print("VALIDATION SUMMARY")
print("=" * 65)

print(f"Passed: {passed}/24")
print(f"Failed: {failed}/24")

if total_pixels:
    print(f"Total pixels: {total_pixels:,}")
    print(f"Changed pixels: {total_changed:,}")
    print(
        "Overall changed percentage:",
        f"{100 * total_changed / total_pixels:.4f}%"
    )

if passed == 24 and failed == 0:
    print("\nSUCCESS: All processed arrays are valid.")
else:
    print("\nWARNING: Check the failed cities.")
