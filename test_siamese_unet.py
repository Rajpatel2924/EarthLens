
import torch

from siamese_unet import SiameseUNet

print("=" * 55)
print("EARTHLENS SIAMESE U-NET TEST")
print("=" * 55)

device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

print("Selected device:", device)

model = SiameseUNet(
    in_channels=19,
    base_channels=16
).to(device)

# Small test batch.
date1 = torch.randn(
    2, 19, 128, 128, device=device
)

date2 = torch.randn(
    2, 19, 128, 128, device=device
)

model.eval()

with torch.no_grad():
    output = model(date1, date2)

print("Date 1 shape:", date1.shape)
print("Date 2 shape:", date2.shape)
print("Prediction shape:", output.shape)
print("Output finite:", torch.isfinite(output).all().item())

probabilities = torch.sigmoid(output)

print(
    "Probability range:",
    probabilities.min().item(),
    probabilities.max().item()
)

parameter_count = sum(
    p.numel() for p in model.parameters()
)

print("Model parameters:", parameter_count)

assert output.shape == (2, 1, 128, 128)
assert torch.isfinite(output).all()

print("\nPASS: Siamese U-Net forward pass successful!")
