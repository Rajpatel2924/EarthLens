
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path


# ============================================================
# 1. PATHS AND CONFIGURATION
# ============================================================

PROJECT_ROOT = Path.home() / "EarthLens"

DATA_ROOT = (
    PROJECT_ROOT
    / "datasets"
    / "OSCD"
    / "processed"
    / "prepared"
)

OUTPUT_ROOT = DATA_ROOT / "visualizations"
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

# Start with one sparse-change city and one higher-change city.
CITIES = ["paris", "dubai"]

# Band order in the saved arrays:
# B01=0, B02=1, B03=2, B04=3, ...
#
# RGB composite:
# Red   = B04
# Green = B03
# Blue  = B02

RGB_INDICES = [3, 2, 1]


# ============================================================
# 2. LOAD PROCESSED CITY ARRAYS
# ============================================================

def load_city(city):

    city_folder = DATA_ROOT / city

    image_path = city_folder / "image_pair.npy"
    mask_path = city_folder / "binary_mask.npy"

    if not image_path.exists():
        raise FileNotFoundError(image_path)

    if not mask_path.exists():
        raise FileNotFoundError(mask_path)

    image_pair = np.load(
        image_path,
        allow_pickle=False
    )

    mask = np.load(
        mask_path,
        allow_pickle=False
    )

    if image_pair.shape[:2] != (2, 13):
        raise ValueError(
            f"Unexpected image shape: {image_pair.shape}"
        )

    if image_pair.shape[2:] != mask.shape:
        raise ValueError(
            "Image and mask dimensions do not match"
        )

    return image_pair, mask


# ============================================================
# 3. CREATE COMPARABLE RGB IMAGES
# ============================================================

def create_rgb_pair(image_pair):

    earlier_rgb = image_pair[0, RGB_INDICES].astype(
        np.float32
    )

    later_rgb = image_pair[1, RGB_INDICES].astype(
        np.float32
    )

    # Use shared percentile limits for each RGB channel
    # across both dates. This avoids independently stretching
    # the two dates and making their brightness incomparable.

    earlier_display = np.zeros_like(
        earlier_rgb,
        dtype=np.float32
    )

    later_display = np.zeros_like(
        later_rgb,
        dtype=np.float32
    )

    for channel in range(3):

        combined = np.concatenate([
            earlier_rgb[channel].ravel(),
            later_rgb[channel].ravel()
        ])

        low, high = np.percentile(
            combined,
            [2, 98]
        )

        if high <= low:
            high = low + 1.0

        earlier_display[channel] = np.clip(
            (earlier_rgb[channel] - low) / (high - low),
            0,
            1
        )

        later_display[channel] = np.clip(
            (later_rgb[channel] - low) / (high - low),
            0,
            1
        )

    # Matplotlib expects channels in the last dimension.
    earlier_display = np.moveaxis(
        earlier_display,
        0,
        -1
    )

    later_display = np.moveaxis(
        later_display,
        0,
        -1
    )

    return earlier_display, later_display


# ============================================================
# 4. VISUALIZE EARLIER, LATER, MASK AND OVERLAY
# ============================================================

def visualize_city(city):

    print("\n" + "=" * 65)
    print(f"VISUALIZING: {city.upper()}")
    print("=" * 65)

    image_pair, mask = load_city(city)

    earlier_rgb, later_rgb = create_rgb_pair(
        image_pair
    )

    changed_pixels = int(
        np.count_nonzero(mask == 1)
    )

    total_pixels = int(mask.size)

    changed_percentage = (
        100 * changed_pixels / total_pixels
    )

    # Red overlay for changed pixels.
    overlay = later_rgb.copy()

    red = np.zeros_like(overlay)
    red[..., 0] = 1.0

    alpha = 0.45

    changed = mask == 1

    overlay[changed] = (
        (1 - alpha) * overlay[changed]
        + alpha * red[changed]
    )

    # --------------------------------------------------------
    # Create four visualization panels
    # --------------------------------------------------------

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(14, 11)
    )

    fig.suptitle(
        f"EarthLens - {city.upper()} Change Inspection",
        fontsize=17,
        fontweight="bold"
    )

    axes[0, 0].imshow(earlier_rgb)
    axes[0, 0].set_title(
        "1. Earlier Satellite Image (RGB)"
    )

    axes[0, 1].imshow(later_rgb)
    axes[0, 1].set_title(
        "2. Later Satellite Image (RGB)"
    )

    axes[1, 0].imshow(
        mask,
        cmap="gray",
        vmin=0,
        vmax=1
    )
    axes[1, 0].set_title(
        "3. Ground-Truth Binary Change Mask"
    )

    axes[1, 1].imshow(overlay)
    axes[1, 1].set_title(
        "4. Changed Pixels Highlighted in Red"
    )

    for ax in axes.ravel():
        ax.axis("off")

    fig.text(
        0.5,
        0.025,
        (
            f"Changed pixels: {changed_pixels:,} / "
            f"{total_pixels:,} ({changed_percentage:.4f}%)"
        ),
        ha="center",
        fontsize=11
    )

    plt.tight_layout(
        rect=[0, 0.05, 1, 0.94]
    )

    output_path = (
        OUTPUT_ROOT
        / f"{city}_change_inspection.png"
    )

    plt.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Changed percentage:", f"{changed_percentage:.4f}%")
    print("Saved:", output_path)


# ============================================================
# 5. RUN VISUALIZATION
# ============================================================

def main():

    print("=" * 65)
    print("EARTHLENS - SATELLITE CHANGE VISUALIZATION")
    print("=" * 65)

    for city in CITIES:
        visualize_city(city)

    print("\n" + "=" * 65)
    print("VISUALIZATION COMPLETED")
    print("=" * 65)

    print("Output folder:", OUTPUT_ROOT)


if __name__ == "__main__":
    main()
