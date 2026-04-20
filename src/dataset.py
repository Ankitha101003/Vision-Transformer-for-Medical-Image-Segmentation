"""
Dataset for medical image segmentation.

Supports the Medical Segmentation Decathlon format:
  - Images: NIfTI (.nii / .nii.gz) 3D volumes or 2D PNG/TIFF slices
  - Labels: Same format as images, integer class labels per voxel/pixel

For 3D volumes, each 2D axial slice is treated as an independent sample,
which is the standard approach for slice-by-slice 2D segmentation.
"""

import logging
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)


class SegmentationDataset(Dataset[dict[str, torch.Tensor]]):
    """
    Medical image segmentation dataset.

    Expects a root directory with structure::

        root/
          images/
            case_001.npy   # (H, W) float32 normalised to [0, 1]
            case_002.npy
            ...
          labels/
            case_001.npy   # (H, W) int64 class indices
            case_002.npy
            ...

    ``generate_sample_data.py`` creates this layout from scratch for testing.

    Args:
        root:        Path to dataset root directory.
        split:       One of "train", "val", "test".
        transforms:  Callable applied to {"image": tensor, "label": tensor}.
        num_classes: Total number of segmentation classes.
        val_frac:    Fraction of data used for validation (ignored for "test").
        test_frac:   Fraction of data used for testing.
        seed:        Random seed for reproducible splits.
    """

    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        transforms: Optional[Callable[[dict[str, torch.Tensor]], dict[str, torch.Tensor]]] = None,
        num_classes: int = 9,
        val_frac: float = 0.15,
        test_frac: float = 0.10,
        seed: int = 42,
    ) -> None:
        assert split in ("train", "val", "test"), f"Invalid split: {split!r}"
        self.root = Path(root)
        self.split = split
        self.transforms = transforms
        self.num_classes = num_classes

        image_dir = self.root / "images"
        label_dir = self.root / "labels"

        if not image_dir.exists():
            raise FileNotFoundError(f"Image directory not found: {image_dir}")
        if not label_dir.exists():
            raise FileNotFoundError(f"Label directory not found: {label_dir}")

        # Collect matched (image, label) pairs
        image_files = sorted(image_dir.glob("*.npy"))
        if not image_files:
            raise FileNotFoundError(f"No .npy files found in {image_dir}")

        pairs: list[tuple[Path, Path]] = []
        for img_path in image_files:
            lbl_path = label_dir / img_path.name
            if lbl_path.exists():
                pairs.append((img_path, lbl_path))
            else:
                logger.warning("No matching label for %s — skipping.", img_path.name)

        if not pairs:
            raise RuntimeError("No matched image-label pairs found.")

        # Reproducible split
        rng = np.random.default_rng(seed)
        indices = rng.permutation(len(pairs)).tolist()
        n_test = max(1, int(len(pairs) * test_frac))
        n_val  = max(1, int(len(pairs) * val_frac))

        if split == "test":
            chosen = indices[:n_test]
        elif split == "val":
            chosen = indices[n_test: n_test + n_val]
        else:
            chosen = indices[n_test + n_val:]

        self.samples: list[tuple[Path, Path]] = [pairs[i] for i in chosen]
        logger.info(
            "SegmentationDataset [%s]: %d samples from %s",
            split, len(self.samples), self.root,
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        img_path, lbl_path = self.samples[idx]

        image = np.load(img_path).astype(np.float32)   # (H, W)
        label = np.load(lbl_path).astype(np.int64)     # (H, W)

        # Add channel dim: (H, W) → (1, H, W)
        image_t = torch.from_numpy(image).unsqueeze(0)
        label_t = torch.from_numpy(label)

        sample: dict[str, torch.Tensor] = {"image": image_t, "label": label_t}

        if self.transforms is not None:
            sample = self.transforms(sample)

        return sample

    def class_weights(self) -> torch.Tensor:
        """
        Compute inverse-frequency class weights over the full dataset.
        Useful for initialising a weighted loss function.
        """
        counts = torch.zeros(self.num_classes, dtype=torch.float64)
        for _, lbl_path in self.samples:
            lbl = np.load(lbl_path).astype(np.int64)
            for c in range(self.num_classes):
                counts[c] += (lbl == c).sum()
        # Inverse frequency, normalised
        weights = 1.0 / (counts + 1e-6)
        return (weights / weights.sum()).float()
