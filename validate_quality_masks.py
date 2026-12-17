
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import csv

# ==================================================
# 1. PATH CONFIGURATION
# ==================================================

ROOT = Path.home() / "EarthLens" / "datasets" / "OSCD"

PROCESSED = ROOT / "processed" / "paris"
QUALITY = PROCESSED / "quality_assessment"
OUTPUT = QUALITY / "validation"

OUTPUT.mkdir(parents=True, exist_ok=True)


# ==================================================
# 2. LOAD REFERENCE CHANGE MASK
# ==================================================

change_mask = np.load(
    PROCESSED / "paris_binary_mask.npy"
).astype(bool)

total_pixels = change_mask.size

print("\nReference change mask loaded.")
print("Shape:", change_mask.shape)
print("Total pixels:", total_pixels)
print("Changed pixels:", np.count_nonzero(change_mask))


# ==================================================
# 3. LOAD CLOUD AND SHADOW CANDIDATES
# ==================================================

earlier_cloud = np.load(
    QUALITY / "earlier_cloud_candidates.npy"
).astype(bool)

later_cloud = np.load(
    QUALITY / "later_cloud_candidates.npy"
).astype(bool)

earlier_shadow = np.load(
    QUALITY / "earlier_shadow_candidates.npy"
).astype(bool)

later_shadow = np.load(
    QUALITY / "later_shadow_candidates.npy"
).astype(bool)


# ==================================================
# 4. VALIDATE ARRAY DIMENSIONS
# ==================================================

masks = {
    "Earlier cloud": earlier_cloud,
    "Later cloud": later_cloud,
    "Earlier shadow": earlier_shadow,
    "Later shadow": later_shadow
}

for name, mask in masks.items():

    if mask.shape != change_mask.shape:
        raise ValueError(f"Dimension mismatch: {name}")

print("\nAll mask dimensions match.")


# ==================================================
# 5. CREATE TEMPORAL UNION MASKS
# ==================================================

cloud_union = earlier_cloud | later_cloud

shadow_union = earlier_shadow | later_shadow

quality_union = cloud_union | shadow_union


# ==================================================
# 6. CALCULATE METRICS
# ==================================================

def calculate_metrics(candidate, reference):

    intersection = np.count_nonzero(
        candidate & reference
    )

    candidate_count = np.count_nonzero(candidate)

    reference_count = np.count_nonzero(reference)

    union_count = np.count_nonzero(
        candidate | reference
    )

    # A. Percentage of the entire image flagged
    candidate_area_percent = (
        candidate_count / total_pixels * 100
        if total_pixels else 0
    )

    # B. Percentage of candidates overlapping changes
    candidate_overlap_percent = (
        intersection / candidate_count * 100
        if candidate_count else 0
    )

    # C. Percentage of reference changes covered
    change_coverage_percent = (
        intersection / reference_count * 100
        if reference_count else 0
    )

    # D. Intersection over Union
    iou_percent = (
        intersection / union_count * 100
        if union_count else 0
    )

    return {
        "candidate_pixels": candidate_count,
        "reference_change_pixels": reference_count,
        "overlap_pixels": intersection,
        "candidate_area_percent": candidate_area_percent,
        "candidate_overlap_percent": candidate_overlap_percent,
        "change_coverage_percent": change_coverage_percent,
        "iou_percent": iou_percent
    }


# ==================================================
# 7. ANALYZE EACH MASK
# ==================================================

analyses = {
    "Earlier cloud": earlier_cloud,
    "Later cloud": later_cloud,
    "Earlier shadow": earlier_shadow,
    "Later shadow": later_shadow,
    "Cloud union": cloud_union,
    "Shadow union": shadow_union,
    "Combined quality union": quality_union
}

results = []

print("\n" + "=" * 125)
print("QUALITY MASK VALIDATION RESULTS")
print("=" * 125)

print(
    f"{'Mask':<25}"
    f"{'Candidates':>11}"
    f"{'Overlap':>10}"
    f"{'Area %':>11}"
    f"{'Candidate overlap %':>22}"
    f"{'Change coverage %':>21}"
    f"{'IoU %':>10}"
)

print("-" * 125)

for name, candidate in analyses.items():

    metrics = calculate_metrics(
        candidate,
        change_mask
    )

    results.append({
        "mask": name,
        **metrics
    })

    print(
        f"{name:<25}"
        f"{metrics['candidate_pixels']:>11}"
        f"{metrics['overlap_pixels']:>10}"
        f"{metrics['candidate_area_percent']:>10.3f}%"
        f"{metrics['candidate_overlap_percent']:>21.3f}%"
        f"{metrics['change_coverage_percent']:>20.3f}%"
        f"{metrics['iou_percent']:>9.3f}%"
    )


# ==================================================
# 8. SAVE METRICS TO CSV
# ==================================================

csv_path = OUTPUT / "quality_validation_metrics.csv"

with open(csv_path, "w", newline="") as file:

    fieldnames = [
        "mask",
        "candidate_pixels",
        "reference_change_pixels",
        "overlap_pixels",
        "candidate_area_percent",
        "candidate_overlap_percent",
        "change_coverage_percent",
        "iou_percent"
    ]

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(results)


# ==================================================
# 9. VISUALIZE VALIDATION RESULTS
# ==================================================

fig, axes = plt.subplots(
    2, 3,
    figsize=(16, 11)
)

axes[0, 0].imshow(change_mask, cmap="gray")
axes[0, 0].set_title("OSCD Reference Change Mask")

axes[0, 1].imshow(cloud_union, cmap="Reds")
axes[0, 1].set_title("Cloud Candidate Union")

axes[0, 2].imshow(cloud_union, cmap="Reds")
axes[0, 2].imshow(change_mask, cmap="Blues", alpha=0.5)
axes[0, 2].set_title("Cloud Candidates + Reference Changes")

axes[1, 0].imshow(shadow_union, cmap="gray")
axes[1, 0].set_title("Shadow Candidate Union")

axes[1, 1].imshow(shadow_union, cmap="Blues")
axes[1, 1].imshow(change_mask, cmap="Reds", alpha=0.5)
axes[1, 1].set_title("Shadow Candidates + Reference Changes")

axes[1, 2].imshow(quality_union, cmap="gray")
axes[1, 2].imshow(change_mask, cmap="Reds", alpha=0.5)
axes[1, 2].set_title("Combined Candidates + Changes")

for ax in axes.flat:
    ax.axis("off")

plt.tight_layout()

figure_path = OUTPUT / "quality_mask_validation.png"

plt.savefig(
    figure_path,
    dpi=200,
    bbox_inches="tight"
)


# ==================================================
# 10. FINAL REPORT
# ==================================================

print("\n" + "=" * 70)
print("QUALITY MASK VALIDATION COMPLETED")
print("=" * 70)

print("\nMetrics CSV:")
print(csv_path)

print("\nVisualization:")
print(figure_path)

print("\nOriginal satellite images were not modified.")

print(
    "\nIMPORTANT: These overlap measurements are diagnostic, "
    "not cloud/shadow classification accuracy."
)

print("=" * 70)

plt.show()
