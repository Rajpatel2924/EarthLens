
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from siamese_unet import SiameseUNet
from earthlens_dataset import EarthLensPatchDataset


print("=" * 60)
print("EARTHLENS TRAINING STEP TEST")
print("=" * 60)

# 1. Select device
device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)
print("Selected device:", device)

# 2. Load a real training batch
dataset = EarthLensPatchDataset(
    patch_size=128,
    samples_per_epoch=1000,
    positive_probability=0.5,
    seed=42
)

loader = DataLoader(
    dataset,
    batch_size=2,
    shuffle=False,
    num_workers=0
)

date1, date2, masks = next(iter(loader))

date1 = date1.to(device)
date2 = date2.to(device)
masks = masks.to(device)

print("Date 1:", date1.shape)
print("Date 2:", date2.shape)
print("Masks:", masks.shape)
print("Changed pixels in batch:", masks.sum().item())

# 3. Initialize model
model = SiameseUNet(
    in_channels=19,
    base_channels=16
).to(device)

model.train()

# 4. Define optimizer and losses
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=1e-4,
    weight_decay=1e-4
)

bce_loss_fn = nn.BCEWithLogitsLoss()

# 5. Forward pass
optimizer.zero_grad()

logits = model(date1, date2)

# Binary cross entropy
bce_loss = bce_loss_fn(logits, masks)

# Dice loss
probabilities = torch.sigmoid(logits)

intersection = (probabilities * masks).sum(dim=(1, 2, 3))

denominator = (
    probabilities.sum(dim=(1, 2, 3))
    + masks.sum(dim=(1, 2, 3))
)

dice_score = (
    (2.0 * intersection + 1.0)
    / (denominator + 1.0)
)

dice_loss = 1.0 - dice_score.mean()

# Combined loss
loss = bce_loss + dice_loss

print("\nBCE Loss:", bce_loss.item())
print("Dice Loss:", dice_loss.item())
print("Combined Loss:", loss.item())

# 6. Backward pass
loss.backward()

# 7. Verify gradients
gradients_finite = all(
    p.grad is None or torch.isfinite(p.grad).all().item()
    for p in model.parameters()
)

has_gradient = any(
    p.grad is not None
    for p in model.parameters()
)

print("\nGradients finite:", gradients_finite)
print("Gradients available:", has_gradient)

# 8. Verify optimizer updates parameters
first_parameter = next(model.parameters())
before_update = first_parameter.detach().clone()

optimizer.step()

after_update = first_parameter.detach()
parameters_changed = not torch.equal(
    before_update,
    after_update
)

print("Parameters updated:", parameters_changed)

if device.type == "mps":
    torch.mps.synchronize()

# 9. Final validation
assert torch.isfinite(loss).item()
assert gradients_finite
assert has_gradient
assert parameters_changed

print("\nPASS: Forward, backward and optimizer steps successful!")
