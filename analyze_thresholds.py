
import csv
import os
import numpy as np
import torch

from siamese_unet import SiameseUNet


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

PATCH_SIZE = 128

DATA_PATH = (
    "datasets/OSCD/processed/model_inputs/"
    "paris/paris_model_dataset.npz"
)

CHECKPOINT_PATH = "checkpoints/best_siamese_unet.pth"

OUTPUT_DIR = "validation_analysis"
os.makedirs(OUTPUT_DIR, exist_ok=True)

THRESHOLDS = np.arange(0.05, 1.00, 0.05)


# --------------------------------------------------
# 2. Load Paris data
# --------------------------------------------------

print("Loading Paris validation data...")

with np.load(DATA_PATH) as data:
    X = data["X"].astype(np.float32)
    validity = data["index_validity"].astype(np.float32)
    y = data["y"].astype(np.uint8)

X = np.concatenate([X, validity], axis=1)

print("Input shape:", X.shape)
print("Label shape:", y.shape)
print("Actual changed pixels:", int(y.sum()))


# --------------------------------------------------
# 3. Load trained model
# --------------------------------------------------

print("\nLoading trained checkpoint...")

model = SiameseUNet(
    in_channels=19,
    base_channels=16
).to(DEVICE)

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("Checkpoint epoch:", checkpoint["epoch"])
print("Device:", DEVICE)


# --------------------------------------------------
# 4. Generate probability map
# --------------------------------------------------

height, width = y.shape

padded_height = (
    (height + PATCH_SIZE - 1) // PATCH_SIZE
) * PATCH_SIZE

padded_width = (
    (width + PATCH_SIZE - 1) // PATCH_SIZE
) * PATCH_SIZE

padded_X = np.pad(
    X,
    (
        (0, 0),
        (0, 0),
        (0, padded_height - height),
        (0, padded_width - width)
    ),
    mode="constant",
    constant_values=0
)

probability_map = np.zeros(
    (padded_height, padded_width),
    dtype=np.float32
)

print("\nGenerating predictions...")

with torch.no_grad():

    for top in range(0, padded_height, PATCH_SIZE):

        for left in range(0, padded_width, PATCH_SIZE):

            patch1 = padded_X[
                0, :, top:top + PATCH_SIZE,
                left:left + PATCH_SIZE
            ]

            patch2 = padded_X[
                1, :, top:top + PATCH_SIZE,
                left:left + PATCH_SIZE
            ]

            date1 = torch.from_numpy(
                patch1.copy()
            ).unsqueeze(0).to(DEVICE)

            date2 = torch.from_numpy(
                patch2.copy()
            ).unsqueeze(0).to(DEVICE)

            logits = model(date1, date2)

            probabilities = torch.sigmoid(logits)

            probability_map[
                top:top + PATCH_SIZE,
                left:left + PATCH_SIZE
            ] = probabilities[0, 0].cpu().numpy()

if DEVICE.type == "mps":
    torch.mps.synchronize()

probability_map = probability_map[:height, :width]

np.save(
    os.path.join(OUTPUT_DIR, "paris_probability_map.npy"),
    probability_map
)

print("Probability map saved.")
print(
    "Probability range:",
    float(probability_map.min()),
    float(probability_map.max())
)


# --------------------------------------------------
# 5. Evaluate multiple thresholds
# --------------------------------------------------

results = []

for threshold in THRESHOLDS:

    predictions = (
        probability_map >= threshold
    ).astype(np.uint8)

    tp = int(((predictions == 1) & (y == 1)).sum())
    fp = int(((predictions == 1) & (y == 0)).sum())
    fn = int(((predictions == 0) & (y == 1)).sum())

    precision = (
        tp / (tp + fp)
        if tp + fp else 0.0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn else 0.0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    iou = (
        tp / (tp + fp + fn)
        if tp + fp + fn else 0.0
    )

    results.append({
        "threshold": round(float(threshold), 2),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "iou": iou,
        "predicted_changed": int(predictions.sum()),
        "TP": tp,
        "FP": fp,
        "FN": fn
    })


# --------------------------------------------------
# 6. Display results
# --------------------------------------------------

print("\n" + "=" * 90)
print("PARIS THRESHOLD ANALYSIS")
print("=" * 90)

print(
    f"{'Threshold':<12}"
    f"{'Precision':<13}"
    f"{'Recall':<13}"
    f"{'F1':<13}"
    f"{'IoU':<13}"
    f"{'Pred. Changed':<15}"
)

for row in results:

    print(
        f"{row['threshold']:<12.2f}"
        f"{row['precision']:<13.4f}"
        f"{row['recall']:<13.4f}"
        f"{row['f1']:<13.4f}"
        f"{row['iou']:<13.4f}"
        f"{row['predicted_changed']:<15}"
    )


# --------------------------------------------------
# 7. Identify best threshold by F1
# --------------------------------------------------

best_result = max(results, key=lambda r: r["f1"])

print("\nBest threshold by validation F1:")
print("Threshold:", best_result["threshold"])
print("Precision:", round(best_result["precision"], 4))
print("Recall:", round(best_result["recall"], 4))
print("F1:", round(best_result["f1"], 4))
print("IoU:", round(best_result["iou"], 4))
print("Predicted changed:", best_result["predicted_changed"])


# --------------------------------------------------
# 8. Save results
# --------------------------------------------------

csv_path = os.path.join(
    OUTPUT_DIR,
    "threshold_results.csv"
)

with open(csv_path, "w", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(results[0].keys())
    )

    writer.writeheader()
    writer.writerows(results)

print("\nResults saved:", csv_path)
print("Probability map:", OUTPUT_DIR + "/paris_probability_map.npy")
print("\nThreshold analysis completed.")
