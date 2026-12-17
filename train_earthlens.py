
import os
import csv
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import DataLoader

from siamese_unet import SiameseUNet
from earthlens_dataset import EarthLensPatchDataset


# ============================================================
# 1. CONFIGURATION
# ============================================================

SEED = 42

EPOCHS = 10
BATCH_SIZE = 2
PATCH_SIZE = 128
SAMPLES_PER_EPOCH = 500

LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
PATIENCE = 4

VALIDATION_PATH = (
    "datasets/OSCD/processed/model_inputs/"
    "paris/paris_model_dataset.npz"
)

CHECKPOINT_DIR = "checkpoints"
HISTORY_PATH = "training_history.csv"

os.makedirs(CHECKPOINT_DIR, exist_ok=True)


# ============================================================
# 2. REPRODUCIBILITY
# ============================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

print("=" * 65)
print("EARTHLENS SIAMESE U-NET TRAINING")
print("=" * 65)
print("Device:", device)
print("Epochs:", EPOCHS)
print("Batch size:", BATCH_SIZE)
print("Patch size:", PATCH_SIZE)
print("Samples per epoch:", SAMPLES_PER_EPOCH)


# ============================================================
# 3. TRAINING DATASET
# ============================================================

train_dataset = EarthLensPatchDataset(
    patch_size=PATCH_SIZE,
    samples_per_epoch=SAMPLES_PER_EPOCH,
    positive_probability=0.5,
    seed=SEED
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    drop_last=False
)

print("\nTraining patches per epoch:", len(train_dataset))
print("Training batches per epoch:", len(train_loader))


# ============================================================
# 4. LOAD PARIS VALIDATION DATA
# ============================================================

print("\nLoading Paris validation data...")

with np.load(VALIDATION_PATH) as data:
    X = data["X"].astype(np.float32)
    validity = data["index_validity"].astype(np.float32)
    y = data["y"].astype(np.uint8)

# Original X: (2, 16, H, W)
# Validity:   (2, 3, H, W)
# Final X:    (2, 19, H, W)

X = np.concatenate([X, validity], axis=1)

assert X.shape[0] == 2
assert X.shape[1] == 19
assert X.shape[2:] == y.shape
assert np.isfinite(X).all()

print("Paris input shape:", X.shape)
print("Paris label shape:", y.shape)
print("Paris changed pixels:", int(y.sum()))
print("Paris unchanged pixels:", int((y == 0).sum()))


# ============================================================
# 5. MODEL, LOSS AND OPTIMIZER
# ============================================================

model = SiameseUNet(
    in_channels=19,
    base_channels=16
).to(device)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

bce_loss_fn = nn.BCEWithLogitsLoss()


def combined_loss(logits, masks):
    bce = bce_loss_fn(logits, masks)

    probabilities = torch.sigmoid(logits)

    intersection = (
        probabilities * masks
    ).sum(dim=(1, 2, 3))

    denominator = (
        probabilities.sum(dim=(1, 2, 3))
        + masks.sum(dim=(1, 2, 3))
    )

    dice = (
        2.0 * intersection + 1.0
    ) / (
        denominator + 1.0
    )

    dice_loss = 1.0 - dice.mean()

    return bce + dice_loss


# ============================================================
# 6. PARIS FULL-IMAGE VALIDATION
# ============================================================

def validate_model():

    model.eval()

    _, _, height, width = X.shape

    # Pad image dimensions to multiples of patch size.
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

    prediction_logits = np.zeros(
        (padded_height, padded_width),
        dtype=np.float32
    )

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
                ).unsqueeze(0).to(device)

                date2 = torch.from_numpy(
                    patch2.copy()
                ).unsqueeze(0).to(device)

                logits = model(date1, date2)

                prediction_logits[
                    top:top + PATCH_SIZE,
                    left:left + PATCH_SIZE
                ] = logits[0, 0].cpu().numpy()

    # Remove padding before evaluating.
    prediction_logits = prediction_logits[:height, :width]

    probabilities = 1.0 / (
        1.0 + np.exp(-np.clip(prediction_logits, -80, 80))
    )

    predictions = (probabilities >= 0.5).astype(np.uint8)

    # Metrics on the original, unbalanced Paris image.
    true_positive = int(
        ((predictions == 1) & (y == 1)).sum()
    )

    false_positive = int(
        ((predictions == 1) & (y == 0)).sum()
    )

    false_negative = int(
        ((predictions == 0) & (y == 1)).sum()
    )

    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive > 0 else 0.0
    )

    recall = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative > 0 else 0.0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0 else 0.0
    )

    iou = (
        true_positive /
        (true_positive + false_positive + false_negative)
        if true_positive + false_positive + false_negative > 0
        else 0.0
    )

    # Calculate validation BCE + Dice over the full image.
    target = y.astype(np.float32)

    eps = 1e-7

    bce = -np.mean(
        target * np.log(probabilities + eps)
        + (1 - target) * np.log(1 - probabilities + eps)
    )

    intersection = np.sum(probabilities * target)

    dice = (
        2 * intersection + 1.0
    ) / (
        np.sum(probabilities) + np.sum(target) + 1.0
    )

    val_loss = float(bce + (1.0 - dice))

    return {
        "val_loss": val_loss,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "iou": iou,
        "predicted_changed": int(predictions.sum())
    }


# ============================================================
# 7. TRAINING LOOP
# ============================================================

best_val_loss = float("inf")
epochs_without_improvement = 0

history = []

for epoch in range(EPOCHS):

    model.train()

    total_train_loss = 0.0

    for batch_index, (date1, date2, masks) in enumerate(
        train_loader
    ):

        date1 = date1.to(device)
        date2 = date2.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()

        logits = model(date1, date2)

        loss = combined_loss(logits, masks)

        loss.backward()

        optimizer.step()

        total_train_loss += loss.item()

        if (batch_index + 1) % 50 == 0:
            print(
                f"Epoch {epoch + 1}/{EPOCHS} | "
                f"Batch {batch_index + 1}/{len(train_loader)} | "
                f"Loss: {loss.item():.4f}"
            )

    average_train_loss = (
        total_train_loss / len(train_loader)
    )

    # Validate on complete Paris image.
    metrics = validate_model()

    print("\n" + "-" * 65)
    print(f"Epoch {epoch + 1}/{EPOCHS}")
    print(f"Training Loss: {average_train_loss:.4f}")
    print(f"Validation Loss: {metrics['val_loss']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall: {metrics['recall']:.4f}")
    print(f"F1 Score: {metrics['f1']:.4f}")
    print(f"IoU: {metrics['iou']:.4f}")
    print(
        "Predicted changed pixels:",
        metrics["predicted_changed"]
    )
    print("-" * 65)

    row = {
        "epoch": epoch + 1,
        "train_loss": average_train_loss,
        **metrics
    }

    history.append(row)

    # Save best model based on validation loss.
    if metrics["val_loss"] < best_val_loss:

        best_val_loss = metrics["val_loss"]
        epochs_without_improvement = 0

        checkpoint_path = os.path.join(
            CHECKPOINT_DIR,
            "best_siamese_unet.pth"
        )

        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_val_loss": best_val_loss,
                "validation_metrics": metrics,
                "config": {
                    "in_channels": 19,
                    "base_channels": 16,
                    "patch_size": PATCH_SIZE,
                    "learning_rate": LEARNING_RATE
                }
            },
            checkpoint_path
        )

        print("Best model checkpoint saved:", checkpoint_path)

    else:
        epochs_without_improvement += 1
        print(
            "No validation loss improvement:",
            epochs_without_improvement,
            "/",
            PATIENCE
        )

    # Save training history after every epoch.
    with open(HISTORY_PATH, "w", newline="") as file:

        fieldnames = list(history[0].keys())

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(history)

    if epochs_without_improvement >= PATIENCE:
        print("\nEarly stopping triggered.")
        break

    if device.type == "mps":
        torch.mps.synchronize()


# ============================================================
# 8. TRAINING COMPLETED
# ============================================================

print("\n" + "=" * 65)
print("EARTHLENS TRAINING FINISHED")
print("=" * 65)

print("Best validation loss:", best_val_loss)
print("Checkpoint:", CHECKPOINT_DIR + "/best_siamese_unet.pth")
print("Training history:", HISTORY_PATH)

print("\nTraining experiment completed.")
