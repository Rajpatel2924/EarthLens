
import os
import numpy as np
import torch
from torch.utils.data import Dataset

TRAIN_ROOT = "datasets/OSCD/processed/training_arrays"

TRAIN_CITIES = [
    "aguasclaras",
    "bercy",
    "bordeaux",
    "nantes",
    "saclay_e",
    "abudhabi",
    "cupertino",
    "pisa",
    "beihai",
    "hongkong",
    "beirut",
    "mumbai",
    "rennes"
]


class EarthLensPatchDataset(Dataset):

    def __init__(
        self,
        root=TRAIN_ROOT,
        cities=TRAIN_CITIES,
        patch_size=128,
        samples_per_epoch=1000,
        positive_probability=0.5,
        seed=42
    ):
        self.root = root
        self.cities = cities
        self.patch_size = patch_size
        self.samples_per_epoch = samples_per_epoch
        self.positive_probability = positive_probability
        self.rng = np.random.default_rng(seed)

        self.images = {}
        self.labels = {}
        self.positive_coords = {}

        self.half = patch_size // 2

        if patch_size <= 0 or patch_size % 2 != 0:
            raise ValueError("patch_size must be a positive even number")

        if not 0 <= positive_probability <= 1:
            raise ValueError("positive_probability must be between 0 and 1")

        for city in cities:
            city_dir = os.path.join(root, city)

            X_path = os.path.join(city_dir, "X.npy")
            y_path = os.path.join(city_dir, "y.npy")

            if not os.path.exists(X_path):
                raise FileNotFoundError(X_path)

            if not os.path.exists(y_path):
                raise FileNotFoundError(y_path)

            X = np.load(X_path, mmap_mode="r")
            y = np.load(y_path, mmap_mode="r")

            if X.ndim != 4 or X.shape[:2] != (2, 19):
                raise ValueError(f"{city}: invalid X shape {X.shape}")

            if X.shape[2:] != y.shape:
                raise ValueError(f"{city}: X and y dimensions differ")

            if min(y.shape) < patch_size:
                raise ValueError(f"{city}: image smaller than patch size")

            coords = np.argwhere(y == 1)

            if len(coords) == 0:
                raise ValueError(f"{city}: no changed pixels")

            self.images[city] = X
            self.labels[city] = y
            self.positive_coords[city] = coords

            print(
                f"Loaded {city}: {X.shape}, "
                f"changed pixels={len(coords)}"
            )

    def __len__(self):
        return self.samples_per_epoch

    def _sample_center(self, city):
        y = self.labels[city]
        height, width = y.shape

        if self.rng.random() < self.positive_probability:
            coords = self.positive_coords[city]
            index = self.rng.integers(len(coords))
            cy, cx = coords[index]
            return int(cy), int(cx)

        # Sample an unchanged pixel.
        for _ in range(1000):
            cy = self.rng.integers(height)
            cx = self.rng.integers(width)

            if y[cy, cx] == 0:
                return int(cy), int(cx)

        coords = np.argwhere(y == 0)

        if len(coords) == 0:
            raise ValueError(f"{city}: no unchanged pixels")

        index = self.rng.integers(len(coords))
        cy, cx = coords[index]

        return int(cy), int(cx)

    def __getitem__(self, index):
        city_index = self.rng.integers(len(self.cities))
        city = self.cities[city_index]

        X = self.images[city]
        y = self.labels[city]

        height, width = y.shape
        cy, cx = self._sample_center(city)

        top = min(
            max(cy - self.half, 0),
            height - self.patch_size
        )

        left = min(
            max(cx - self.half, 0),
            width - self.patch_size
        )

        bottom = top + self.patch_size
        right = left + self.patch_size

        image_pair = np.array(
            X[:, :, top:bottom, left:right],
            dtype=np.float32,
            copy=True
        )

        mask = np.array(
            y[top:bottom, left:right],
            dtype=np.float32,
            copy=True
        )

        date1 = torch.from_numpy(image_pair[0])
        date2 = torch.from_numpy(image_pair[1])
        mask = torch.from_numpy(mask).unsqueeze(0)

        return date1, date2, mask
