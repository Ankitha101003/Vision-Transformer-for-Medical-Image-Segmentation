#!/usr/bin/env python3
"""
Generate synthetic segmentation data for testing the pipeline
without needing real medical imaging data.

Produces (H, W) numpy arrays mimicking CT/MRI slices with
organ-like elliptical segmentation masks.

Usage:
    python generate_sample_data.py                   # 200 samples, 9 classes
    python generate_sample_data.py --n 50 --classes 4
"""

import argparse
from pathlib import Path

import numpy as np


def generate_slice(
    size: int = 224,
    num_classes: int = 9,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate one synthetic image + label pair.

    Returns:
        image: (size, size) float32 in [0, 1]
        label: (size, size) int64 class indices
    """
    if rng is None:
        rng = np.random.default_rng()

    # Background image with soft noise (simulate CT tissue texture)
    image = rng.normal(0.3, 0.08, size=(size, size)).astype(np.float32)
    label = np.zeros((size, size), dtype=np.int64)   # 0 = background

    cy, cx = size // 2, size // 2

    # Place num_classes-1 elliptical "organs"
    for cls_idx in range(1, num_classes):
        # Random centre near image centre
        oy = rng.integers(size // 4, 3 * size // 4)
        ox = rng.integers(size // 4, 3 * size // 4)
        ry = rng.integers(size // 12, size // 5)
        rx = rng.integers(size // 12, size // 5)

        yy, xx = np.ogrid[:size, :size]
        mask = ((yy - oy) / ry) ** 2 + ((xx - ox) / rx) ** 2 <= 1.0

        # Organ has higher / lower intensity than background
        intensity = float(rng.uniform(0.5, 0.9))
        image[mask] = rng.normal(intensity, 0.04, size=mask.sum()).clip(0, 1)
        label[mask] = cls_idx

    # Global normalisation to [0, 1]
    image = (image - image.min()) / (image.max() - image.min() + 1e-8)
    return image.astype(np.float32), label.astype(np.int64)


def main() -> None:
    p = argparse.ArgumentParser(description="Generate synthetic segmentation dataset.")
    p.add_argument("--n",       type=int, default=200,              help="Number of samples.")
    p.add_argument("--size",    type=int, default=224,              help="Image size (square).")
    p.add_argument("--classes", type=int, default=9,                help="Number of classes.")
    p.add_argument("--out",     default="data/processed",           help="Output root directory.")
    p.add_argument("--seed",    type=int, default=42,               help="Random seed.")
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    img_dir = Path(args.out) / "images"
    lbl_dir = Path(args.out) / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    for i in range(args.n):
        image, label = generate_slice(size=args.size, num_classes=args.classes, rng=rng)
        fname = f"case_{i:05d}.npy"
        np.save(img_dir / fname, image)
        np.save(lbl_dir / fname, label)

    print(f"✅  Generated {args.n} samples → {args.out}")
    print(f"    Image dir : {img_dir}  ({args.n} .npy files)")
    print(f"    Label dir : {lbl_dir}  ({args.n} .npy files)")
    print(f"    Size      : {args.size}×{args.size}")
    print(f"    Classes   : {args.classes}")


if __name__ == "__main__":
    main()
