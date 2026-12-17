
import csv
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from scipy import ndimage


# ============================================================
# 1. PATH CONFIGURATION
# ============================================================

ROOT = Path.home() / "EarthLens" / "datasets" / "OSCD"

PROCESSED = ROOT / "processed" / "paris"

FEATURE_DIR = PROCESSED / "spectral_features"

ANALYSIS_DIR = PROCESSED / "temporal_analysis"

OUTPUT = ANALYSIS_DIR / "fusion_baseline"

OUTPUT.mkdir(parents=True, exist_ok=True)

CITY = "paris"

# Percentile used to identify large spectral changes.
THRESHOLD_PERCENTILE = 95

# A pixel must be flagged by at least this many indices.
MINIMUM_VOTES = 2

# Remove tiny isolated components in the cleaned result.
MINIMUM_COMPONENT_SIZE = 3


# ============================================================
# 2. LOAD REFERENCE MASK
# ============================================================

reference = np.load(
    PROCESSED / "paris_binary_mask.npy"
).astype(bool)

print("=" * 70)
print("EARTHLENS - MULTI-INDEX SPECTRAL FUSION")
print("=" * 70)

print("\nReference mask loaded.")
print("Shape:", reference.shape)
print("Reference changes:", np.count_nonzero(reference))


# ============================================================
# 3. LOAD TEMPORAL SPECTRAL DIFFERENCES
# ============================================================

index_names = ["NDVI", "NDWI", "NDBI"]

differences = {}

valid_masks = {}

for name in index_names:

    key = name.lower()

    difference_path = (
        FEATURE_DIR / f"{key}_difference.npy"
    )

    validity_path = (
        FEATURE_DIR / f"{key}_difference_valid_mask.npy"
    )

    difference = np.load(difference_path)

    valid_mask = np.load(validity_path).astype(bool)

    if difference.shape != reference.shape:
        raise ValueError(f"{name}: difference shape mismatch")

    if valid_mask.shape != reference.shape:
        raise ValueError(f"{name}: validity mask shape mismatch")

    valid_mask &= np.isfinite(difference)

    differences[name] = difference
    valid_masks[name] = valid_mask

    print(
        f"{name}: valid={np.count_nonzero(valid_mask)}, "
        f"invalid={np.count_nonzero(~valid_mask)}"
    )


# ============================================================
# 4. CREATE COMMON VALIDITY MASK
# ============================================================

common_valid = np.ones(
    reference.shape,
    dtype=bool
)

for name in index_names:

    common_valid &= valid_masks[name]

print("\nCommon valid pixels:", np.count_nonzero(common_valid))
print("Excluded pixels:", np.count_nonzero(~common_valid))

if np.count_nonzero(common_valid) == 0:
    raise ValueError("No common valid pixels available.")


# ============================================================
# 5. CREATE INDIVIDUAL INDEX CANDIDATES
# ============================================================

candidate_masks = {}

thresholds = {}

print("\n" + "=" * 70)
print("INDIVIDUAL INDEX THRESHOLDS")
print("=" * 70)

for name in index_names:

    difference = differences[name]

    absolute_difference = np.abs(difference)

    values = absolute_difference[common_valid]

    threshold = np.percentile(
        values,
        THRESHOLD_PERCENTILE
    )

    candidate = (
        common_valid &
        (absolute_difference >= threshold)
    )

    candidate_masks[name] = candidate

    thresholds[name] = threshold

    print(f"\n{name}")

    print("Threshold:", round(float(threshold), 6))

    print(
        "Candidate pixels:",
        np.count_nonzero(candidate)
    )


# ============================================================
# 6. MULTI-INDEX VOTING
# ============================================================

# Count how many indices identify a pixel as a candidate.

vote_count = np.zeros(
    reference.shape,
    dtype=np.uint8
)

for name in index_names:

    vote_count += candidate_masks[name].astype(np.uint8)


# A pixel is a fused candidate when at least two
# indices identify it as a possible change.

fusion_raw = (
    common_valid &
    (vote_count >= MINIMUM_VOTES)
)

print("\n" + "=" * 70)
print("MULTI-INDEX FUSION")
print("=" * 70)

print("Minimum votes:", MINIMUM_VOTES)

print("Raw fused candidates:", np.count_nonzero(fusion_raw))


# ============================================================
# 7. REMOVE VERY SMALL ISOLATED COMPONENTS
# ============================================================

# This is a simple spatial cleanup step.
# It does not establish whether a region is a real change.

structure = np.ones(
    (3, 3),
    dtype=np.uint8
)

labels, number_of_components = ndimage.label(
    fusion_raw,
    structure=structure
)

component_sizes = np.bincount(
    labels.ravel()
)

# Label 0 represents the background, so exclude it.
keep_components = (
    component_sizes >= MINIMUM_COMPONENT_SIZE
)

keep_components[0] = False

fusion_clean = keep_components[labels]

print("\nConnected components before cleanup:", number_of_components)

print(
    "Minimum component size:",
    MINIMUM_COMPONENT_SIZE
)

print(
    "Cleaned fused candidates:",
    np.count_nonzero(fusion_clean)
)


# ============================================================
# 8. EVALUATION METRICS
# ============================================================

def evaluate_prediction(prediction, reference_mask, valid_mask):

    prediction = prediction & valid_mask

    reference_mask = reference_mask & valid_mask

    true_positive = np.count_nonzero(
        prediction & reference_mask
    )

    false_positive = np.count_nonzero(
        prediction & ~reference_mask
    )

    false_negative = np.count_nonzero(
        ~prediction & reference_mask
    )

    predicted_pixels = np.count_nonzero(prediction)

    reference_pixels = np.count_nonzero(reference_mask)

    precision = (
        true_positive / (true_positive + false_positive)
        if (true_positive + false_positive) else 0
    )

    recall = (
        true_positive / (true_positive + false_negative)
        if (true_positive + false_negative) else 0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) else 0
    )

    union = true_positive + false_positive + false_negative

    iou = (
        true_positive / union
        if union else 0
    )

    return {
        "predicted_pixels": predicted_pixels,
        "reference_pixels": reference_pixels,
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "iou": iou
    }


# ============================================================
# 9. COMPARE INDIVIDUAL AND FUSED PREDICTIONS
# ============================================================

predictions = {
    "NDVI": candidate_masks["NDVI"],
    "NDWI": candidate_masks["NDWI"],
    "NDBI": candidate_masks["NDBI"],
    "Fusion raw": fusion_raw,
    "Fusion cleaned": fusion_clean
}

results = []

print("\n" + "=" * 105)
print("SPECTRAL FUSION EVALUATION")
print("=" * 105)

print(
    f"{'Method':<20}"
    f"{'Predicted':>12}"
    f"{'TP':>9}"
    f"{'FP':>10}"
    f"{'FN':>10}"
    f"{'Precision':>12}"
    f"{'Recall':>10}"
    f"{'F1':>10}"
    f"{'IoU':>10}"
)

print("-" * 105)

for name, prediction in predictions.items():

    metrics = evaluate_prediction(
        prediction,
        reference,
        common_valid
    )

    results.append({
        "method": name,
        **metrics
    })

    print(
        f"{name:<20}"
        f"{metrics['predicted_pixels']:>12}"
        f"{metrics['true_positive']:>9}"
        f"{metrics['false_positive']:>10}"
        f"{metrics['false_negative']:>10}"
        f"{metrics['precision']:>12.4f}"
        f"{metrics['recall']:>10.4f}"
        f"{metrics['f1']:>10.4f}"
        f"{metrics['iou']:>10.4f}"
    )


# ============================================================
# 10. SAVE OUTPUT MASKS
# ============================================================

np.save(
    OUTPUT / "fusion_raw.npy",
    fusion_raw
)

np.save(
    OUTPUT / "fusion_cleaned.npy",
    fusion_clean
)

np.save(
    OUTPUT / "fusion_vote_count.npy",
    vote_count
)

np.save(
    OUTPUT / "fusion_common_valid_mask.npy",
    common_valid
)


# ============================================================
# 11. SAVE METRICS CSV
# ============================================================

csv_path = OUTPUT / "fusion_evaluation_metrics.csv"

with open(csv_path, "w", newline="") as file:

    fieldnames = list(results[0].keys())

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(results)


# ============================================================
# 12. VISUALIZE FUSION RESULTS
# ============================================================

fig, axes = plt.subplots(
    2,
    3,
    figsize=(16, 11)
)

panels = [
    (reference, "OSCD Reference Changes", "gray"),
    (candidate_masks["NDVI"], "NDVI Candidates", "Reds"),
    (candidate_masks["NDWI"], "NDWI Candidates", "Reds"),
    (candidate_masks["NDBI"], "NDBI Candidates", "Reds"),
    (fusion_raw, "Raw Multi-Index Fusion", "Reds"),
    (fusion_clean, "Cleaned Multi-Index Fusion", "Reds")
]

for ax, (image, title, cmap) in zip(axes.flat, panels):

    ax.imshow(image, cmap=cmap, interpolation="nearest")

    ax.set_title(title)

    ax.axis("off")

plt.suptitle(
    f"EarthLens - {CITY.title()} Multi-Index Fusion",
    fontsize=16
)

plt.tight_layout()

figure_path = OUTPUT / "spectral_fusion_comparison.png"

plt.savefig(
    figure_path,
    dpi=200,
    bbox_inches="tight"
)


# ============================================================
# 13. FINAL REPORT
# ============================================================

print("\n" + "=" * 70)
print("SPECTRAL FUSION BASELINE COMPLETED")
print("=" * 70)

print("\nOutput directory:")
print(OUTPUT)

print("\nMetrics CSV:")
print(csv_path)

print("\nVisualization:")
print(figure_path)

print("\nOriginal satellite images were not modified.")

print(
    "\nIMPORTANT: Fusion results are exploratory candidates, "
    "not confirmed real-world changes."
)

plt.show()
