
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import csv

# ============================================================
# 1. PATH CONFIGURATION
# ============================================================

ROOT = Path.home() / "EarthLens" / "datasets" / "OSCD"

PROCESSED = ROOT / "processed" / "paris"

FEATURE_DIR = PROCESSED / "spectral_features"

OUTPUT = PROCESSED / "temporal_analysis"

OUTPUT.mkdir(parents=True, exist_ok=True)

CITY = "paris"

INDEX_NAMES = ["NDVI", "NDWI", "NDBI"]

# Thresholds for absolute spectral difference.
# These are exploratory thresholds, not trained parameters.

FIXED_THRESHOLDS = [
    0.05,
    0.10,
    0.15,
    0.20,
    0.25,
    0.30
]

# Percentile-based thresholds help us inspect
# different levels of spectral-change magnitude.

PERCENTILES = [
    90,
    95,
    97,
    98,
    99,
    99.5,
    99.9
]


# ============================================================
# 2. LOAD REFERENCE CHANGE MASK
# ============================================================

print("=" * 70)
print("EARTHLENS - TEMPORAL SPECTRAL CHANGE ANALYSIS")
print("=" * 70)

reference_path = PROCESSED / "paris_binary_mask.npy"

if not reference_path.exists():
    raise FileNotFoundError(
        f"Reference mask not found: {reference_path}"
    )

reference = np.load(reference_path).astype(bool)

print("\nReference mask loaded.")
print("Shape:", reference.shape)
print("Changed pixels:", np.count_nonzero(reference))
print("Unchanged pixels:", np.count_nonzero(~reference))


# ============================================================
# 3. LOAD TEMPORAL DIFFERENCE ARRAYS
# ============================================================

differences = {}
validity_masks = {}

for name in INDEX_NAMES:

    difference_path = (
        FEATURE_DIR / f"{name.lower()}_difference.npy"
    )

    validity_path = (
        FEATURE_DIR /
        f"{name.lower()}_difference_valid_mask.npy"
    )

    if not difference_path.exists():
        raise FileNotFoundError(
            f"Difference array missing: {difference_path}"
        )

    if not validity_path.exists():
        raise FileNotFoundError(
            f"Validity mask missing: {validity_path}"
        )

    difference = np.load(difference_path).astype(np.float32)

    valid_mask = np.load(validity_path).astype(bool)

    if difference.shape != reference.shape:
        raise ValueError(
            f"{name} difference dimensions do not match reference."
        )

    if valid_mask.shape != reference.shape:
        raise ValueError(
            f"{name} validity dimensions do not match reference."
        )

    # Exclude non-finite values even if the saved
    # validity mask accidentally marks them as valid.

    valid_mask &= np.isfinite(difference)

    differences[name] = difference
    validity_masks[name] = valid_mask

    print(f"\n{name} loaded.")
    print("Valid pixels:", np.count_nonzero(valid_mask))
    print("Invalid pixels:", np.count_nonzero(~valid_mask))


# ============================================================
# 4. CALCULATE METRICS
# ============================================================

def calculate_metrics(prediction, ground_truth, valid_mask):

    prediction = prediction[valid_mask]
    ground_truth = ground_truth[valid_mask]

    true_positive = np.count_nonzero(
        prediction & ground_truth
    )

    false_positive = np.count_nonzero(
        prediction & ~ground_truth
    )

    false_negative = np.count_nonzero(
        ~prediction & ground_truth
    )

    true_negative = np.count_nonzero(
        ~prediction & ~ground_truth
    )

    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive > 0
        else 0.0
    )

    recall = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative > 0
        else 0.0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0
        else 0.0
    )

    iou = (
        true_positive /
        (true_positive + false_positive + false_negative)
        if true_positive + false_positive + false_negative > 0
        else 0.0
    )

    accuracy = (
        (true_positive + true_negative) /
        (true_positive + true_negative +
         false_positive + false_negative)
        if valid_mask.sum() > 0
        else 0.0
    )

    return {
        "TP": true_positive,
        "FP": false_positive,
        "FN": false_negative,
        "TN": true_negative,
        "predicted_pixels": int(np.count_nonzero(prediction)),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "iou": iou,
        "accuracy": accuracy
    }


# ============================================================
# 5. GENERATE THRESHOLD EVALUATIONS
# ============================================================

all_results = []

print("\n" + "=" * 70)
print("THRESHOLD-BASED CHANGE EVALUATION")
print("=" * 70)

for name in INDEX_NAMES:

    print("\n" + "-" * 70)
    print(name, "ANALYSIS")
    print("-" * 70)

    difference = differences[name]

    valid_mask = validity_masks[name]

    ground_truth = reference

    valid_values = np.abs(difference[valid_mask])

    if valid_values.size == 0:
        raise ValueError(f"No valid pixels for {name}")

    print("Mean absolute difference:", np.mean(valid_values))
    print("Median absolute difference:", np.median(valid_values))
    print("Maximum absolute difference:", np.max(valid_values))

    # --------------------------------------------------------
    # Fixed thresholds
    # --------------------------------------------------------

    thresholds = [
        ("fixed", threshold)
        for threshold in FIXED_THRESHOLDS
    ]

    # --------------------------------------------------------
    # Percentile-based thresholds
    # --------------------------------------------------------

    for percentile in PERCENTILES:

        threshold = np.percentile(
            valid_values,
            percentile
        )

        thresholds.append(
            (f"percentile_{percentile}", float(threshold))
        )

    # --------------------------------------------------------
    # Evaluate all thresholds
    # --------------------------------------------------------

    for threshold_type, threshold in thresholds:

        prediction = (
            np.abs(difference) >= threshold
        )

        # Invalid pixels must never become predictions.

        prediction &= valid_mask

        metrics = calculate_metrics(
            prediction,
            ground_truth,
            valid_mask
        )

        result = {
            "index": name,
            "threshold_type": threshold_type,
            "threshold": float(threshold),
            "valid_pixels": int(np.count_nonzero(valid_mask)),
            **metrics
        }

        all_results.append(result)

        print(
            f"{threshold_type:<18}"
            f"Threshold={threshold:.5f} | "
            f"Predicted={metrics['predicted_pixels']:>7} | "
            f"Precision={metrics['precision']:.4f} | "
            f"Recall={metrics['recall']:.4f} | "
            f"F1={metrics['f1']:.4f} | "
            f"IoU={metrics['iou']:.4f}"
        )


# ============================================================
# 6. SAVE METRICS TO CSV
# ============================================================

csv_path = OUTPUT / "spectral_threshold_metrics.csv"

fieldnames = list(all_results[0].keys())

with open(csv_path, "w", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(all_results)

print("\nMetrics saved:", csv_path)


# ============================================================
# 7. VISUALIZE SIGNED DIFFERENCE MAPS
# ============================================================

fig, axes = plt.subplots(
    2,
    3,
    figsize=(17, 10)
)

for column, name in enumerate(INDEX_NAMES):

    difference = differences[name]

    valid_mask = validity_masks[name]

    valid_values = difference[valid_mask]

    # Symmetric color range makes positive and
    # negative differences visually comparable.

    limit = np.percentile(
        np.abs(valid_values),
        98
    )

    limit = max(float(limit), 1e-6)

    display_image = np.where(
        valid_mask,
        difference,
        np.nan
    )

    im1 = axes[0, column].imshow(
        display_image,
        cmap="RdBu_r",
        vmin=-limit,
        vmax=limit
    )

    axes[0, column].set_title(
        f"{name} - Signed Difference"
    )

    axes[0, column].axis("off")

    fig.colorbar(
        im1,
        ax=axes[0, column],
        fraction=0.046,
        pad=0.04
    )

    # Absolute difference map

    absolute_difference = np.abs(difference)

    absolute_display = np.where(
        valid_mask,
        absolute_difference,
        np.nan
    )

    absolute_limit = np.percentile(
        np.abs(valid_values),
        98
    )

    absolute_limit = max(float(absolute_limit), 1e-6)

    im2 = axes[1, column].imshow(
        absolute_display,
        cmap="magma",
        vmin=0,
        vmax=absolute_limit
    )

    axes[1, column].set_title(
        f"{name} - Absolute Difference"
    )

    axes[1, column].axis("off")

    fig.colorbar(
        im2,
        ax=axes[1, column],
        fraction=0.046,
        pad=0.04
    )

plt.suptitle(
    f"EarthLens - {CITY.title()} Temporal Spectral Differences",
    fontsize=16
)

plt.tight_layout()

difference_figure = (
    OUTPUT / "temporal_spectral_difference_maps.png"
)

plt.savefig(
    difference_figure,
    dpi=200,
    bbox_inches="tight"
)

print("\nDifference visualization saved:", difference_figure)


# ============================================================
# 8. VISUALIZE SPECTRAL CHANGE VS REFERENCE MASK
# ============================================================

fig, axes = plt.subplots(
    2,
    3,
    figsize=(17, 10)
)

for column, name in enumerate(INDEX_NAMES):

    difference = differences[name]

    valid_mask = validity_masks[name]

    valid_values = np.abs(difference[valid_mask])

    # Use the 95th percentile as an exploratory
    # visualization threshold.

    threshold = np.percentile(
        valid_values,
        95
    )

    prediction = (
        np.abs(difference) >= threshold
    ) & valid_mask

    # Top row: spectral-change candidates

    candidate_display = np.where(
        valid_mask,
        prediction.astype(float),
        np.nan
    )

    axes[0, column].imshow(
        candidate_display,
        cmap="Reds",
        vmin=0,
        vmax=1
    )

    axes[0, column].set_title(
        f"{name} - Change Candidates\n"
        f"Threshold: {threshold:.4f}"
    )

    axes[0, column].axis("off")

    # Bottom row: compare prediction with reference

    # 0 = neither
    # 1 = prediction only
    # 2 = reference only
    # 3 = both prediction and reference

    comparison = np.zeros(
        reference.shape,
        dtype=np.uint8
    )

    comparison[prediction] = 1

    comparison[reference & valid_mask] = 2

    comparison[
        prediction & reference
    ] = 3

    comparison[~valid_mask] = 0

    axes[1, column].imshow(
        comparison,
        cmap="viridis",
        vmin=0,
        vmax=3
    )

    axes[1, column].set_title(
        f"{name} - Prediction vs Reference"
    )

    axes[1, column].axis("off")

fig.suptitle(
    "EarthLens - Spectral Candidates vs OSCD Reference",
    fontsize=16
)

plt.tight_layout()

comparison_figure = (
    OUTPUT / "spectral_change_reference_comparison.png"
)

plt.savefig(
    comparison_figure,
    dpi=200,
    bbox_inches="tight"
)

print("\nReference comparison saved:", comparison_figure)


# ============================================================
# 9. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("TEMPORAL SPECTRAL ANALYSIS COMPLETED")
print("=" * 70)

print("\nCity:", CITY)

print("\nReference changed pixels:",
      np.count_nonzero(reference))

print("\nGenerated output files:")

for file_path in sorted(OUTPUT.iterdir()):

    if file_path.is_file():

        print(" -", file_path.name)

print("\nImportant interpretation:")
print(
    "Threshold metrics measure correspondence with the OSCD "
    "reference mask. They do not establish that spectral "
    "thresholding is a reliable change detector."
)

print(
    "Thresholds are exploratory and have not been optimized "
    "on an independent validation dataset."
)

print("\nOriginal satellite images were not modified.")

print("=" * 70)

plt.show()
