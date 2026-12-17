
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

DATA_PATH = Path(
    "datasets/OSCD/processed/model_inputs/paris/"
    "paris_model_dataset.npz"
)

PROBABILITY_PATH = Path(
    "validation_analysis/paris_probability_map.npy"
)

OUTPUT_DIR = Path("validation_analysis")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

THRESHOLD = 0.95
CONNECTIVITY = 2  # 8-connected neighbourhood


# --------------------------------------------------
# 2. Load data
# --------------------------------------------------

with np.load(DATA_PATH) as data:
    y = data["y"]

probability = np.load(PROBABILITY_PATH)

prediction = probability >= THRESHOLD

fp_mask = prediction & (y == 0)

print("False Positive pixels:", int(fp_mask.sum()))


# --------------------------------------------------
# 3. Connected component labelling
# --------------------------------------------------

structure = ndimage.generate_binary_structure(
    rank=2,
    connectivity=CONNECTIVITY
)

labels, num_components = ndimage.label(
    fp_mask,
    structure=structure
)

component_sizes = np.bincount(labels.ravel())[1:]

print("\nConnected Component Analysis")
print("--------------------------------")
print("Total FP components:", num_components)

if num_components > 0:
    print("Largest component:", int(component_sizes.max()))
    print("Smallest component:", int(component_sizes.min()))
    print("Average component size:", round(component_sizes.mean(), 2))


# --------------------------------------------------
# 4. Component details
# --------------------------------------------------

objects = ndimage.find_objects(labels)

components = []

for component_id, region in enumerate(objects, start=1):

    if region is None:
        continue

    component_mask = labels[region] == component_id

    rows, cols = np.where(component_mask)

    row_start = region[0].start
    col_start = region[1].start

    global_rows = rows + row_start
    global_cols = cols + col_start

    size = len(rows)

    mean_probability = probability[
        global_rows, global_cols
    ].mean()

    touches_edge = (
        global_rows.min() == 0
        or global_cols.min() == 0
        or global_rows.max() == y.shape[0] - 1
        or global_cols.max() == y.shape[1] - 1
    )

    components.append({
        "id": component_id,
        "size": size,
        "row_min": int(global_rows.min()),
        "row_max": int(global_rows.max()),
        "col_min": int(global_cols.min()),
        "col_max": int(global_cols.max()),
        "mean_probability": float(mean_probability),
        "touches_edge": touches_edge
    })


components.sort(
    key=lambda item: item["size"],
    reverse=True
)

print("\nTop 15 Largest FP Components")
print(
    "ID | Pixels | Row Range | Col Range | "
    "Mean Probability | Edge"
)

for item in components[:15]:

    print(
        f"{item['id']:3d} | "
        f"{item['size']:6d} | "
        f"{item['row_min']}-{item['row_max']} | "
        f"{item['col_min']}-{item['col_max']} | "
        f"{item['mean_probability']:.4f} | "
        f"{item['touches_edge']}"
    )


# --------------------------------------------------
# 5. Component size distribution
# --------------------------------------------------

if num_components > 0:

    bins = [0, 1, 5, 10, 25, 50, 100, 500, np.inf]

    histogram, _ = np.histogram(
        component_sizes,
        bins=bins
    )

    print("\nComponent Size Distribution")

    for i in range(len(bins) - 1):

        print(
            f"{bins[i]}-{bins[i+1]} pixels: "
            f"{histogram[i]} components"
        )


# --------------------------------------------------
# 6. Save component map
# --------------------------------------------------

plt.figure(figsize=(10, 8))

plt.imshow(labels, cmap="nipy_spectral")
plt.title("False Positive Connected Components")
plt.colorbar(label="Component ID")
plt.axis("off")

output_path = OUTPUT_DIR / "paris_fp_components.png"

plt.savefig(output_path, dpi=200, bbox_inches="tight")
plt.show()

print("\nComponent visualization saved:", output_path)


# --------------------------------------------------
# 7. Summary
# --------------------------------------------------

if num_components > 0:

    largest_5 = sum(
        item["size"] for item in components[:5]
    )

    print("\nSummary")
    print("--------------------------------")
    print("Total FP pixels:", int(fp_mask.sum()))
    print("Total components:", num_components)

    print(
        "FP pixels in largest 5 components:",
        largest_5
    )

    print(
        "Percentage in largest 5 components:",
        round(100 * largest_5 / fp_mask.sum(), 2),
        "%"
    )

print("\nFP clustering analysis completed.")
