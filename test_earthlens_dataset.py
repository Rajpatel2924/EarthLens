
import torch
from torch.utils.data import DataLoader

from earthlens_dataset import EarthLensPatchDataset

dataset = EarthLensPatchDataset(
    patch_size=128,
    samples_per_epoch=20,
    positive_probability=0.5,
    seed=42
)

loader = DataLoader(
    dataset,
    batch_size=4,
    shuffle=False,
    num_workers=0
)

print("\n" + "=" * 55)
print("EARTHLENS PATCH DATASET TEST")
print("=" * 55)

for batch_index, (date1, date2, mask) in enumerate(loader):

    print(f"\nBatch {batch_index + 1}")
    print("Date 1:", date1.shape)
    print("Date 2:", date2.shape)
    print("Mask:", mask.shape)

    print("Date 1 finite:", torch.isfinite(date1).all().item())
    print("Date 2 finite:", torch.isfinite(date2).all().item())

    print("Mask values:", torch.unique(mask))
    print("Changed pixels in batch:", int(mask.sum().item()))

    assert date1.shape == (4, 19, 128, 128)
    assert date2.shape == (4, 19, 128, 128)
    assert mask.shape == (4, 1, 128, 128)

print("\nPASS: PyTorch patch Dataset works!")
