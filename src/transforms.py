"""
Data augmentation transforms for medical image segmentation.

All transforms operate on dicts of the form:
    {"image": torch.Tensor (C, H, W), "label": torch.Tensor (H, W)}

Heavy augmentation strategies applied during training:
  - Random horizontal / vertical flip
  - Random rotation
  - Random elastic deformation
  - Random affine (scale + translate)
  - Intensity jitter (brightness, contrast, gamma)
  - Random Gaussian noise
  - Random Gaussian blur
  - Normalisation to zero mean / unit std
"""

import random
from typing import Callable

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Type alias
# ---------------------------------------------------------------------------

Sample = dict[str, torch.Tensor]
Transform = Callable[[Sample], Sample]


# ---------------------------------------------------------------------------
# Individual transforms
# ---------------------------------------------------------------------------

class RandomHorizontalFlip:
    def __init__(self, p: float = 0.5) -> None:
        self.p = p

    def __call__(self, sample: Sample) -> Sample:
        if random.random() < self.p:
            return {
                "image": torch.flip(sample["image"].clone(), dims=[-1]),
                "label": torch.flip(sample["label"].clone(), dims=[-1]),
            }
        return sample


class RandomVerticalFlip:
    def __init__(self, p: float = 0.5) -> None:
        self.p = p

    def __call__(self, sample: Sample) -> Sample:
        if random.random() < self.p:
            return {
                "image": torch.flip(sample["image"].clone(), dims=[-2]),
                "label": torch.flip(sample["label"].clone(), dims=[-2]),
            }
        return sample


class RandomRotation90:
    """Randomly rotate by 0 / 90 / 180 / 270 degrees."""

    def __init__(self, p: float = 0.5) -> None:
        self.p = p

    def __call__(self, sample: Sample) -> Sample:
        if random.random() < self.p:
            k = random.randint(1, 3)
            sample["image"] = torch.rot90(sample["image"], k=k, dims=[-2, -1])
            sample["label"] = torch.rot90(sample["label"], k=k, dims=[-2, -1])
        return sample


class RandomElasticDeformation:
    """
    Elastic deformation via smoothed random displacement fields.
    Simulates tissue deformations common in medical images.
    """

    def __init__(
        self,
        alpha: float = 34.0,
        sigma: float = 4.0,
        p: float = 0.3,
    ) -> None:
        self.alpha = alpha
        self.sigma = sigma
        self.p = p

    def __call__(self, sample: Sample) -> Sample:
        if random.random() >= self.p:
            return sample

        image = sample["image"]          # (C, H, W)
        label = sample["label"]          # (H, W)
        _, H, W = image.shape

        # Random displacement field
        dx = torch.randn(1, 1, H, W) * self.alpha
        dy = torch.randn(1, 1, H, W) * self.alpha

        # Smooth with average pooling (approximates Gaussian)
        k = max(3, int(self.sigma) * 2 + 1)
        dx = F.avg_pool2d(dx, kernel_size=k, stride=1, padding=k // 2)
        dy = F.avg_pool2d(dy, kernel_size=k, stride=1, padding=k // 2)

        # Build sampling grid
        grid_y, grid_x = torch.meshgrid(
            torch.linspace(-1, 1, H), torch.linspace(-1, 1, W), indexing="ij"
        )
        grid_x = (grid_x + dx.squeeze() / W).clamp(-1, 1)
        grid_y = (grid_y + dy.squeeze() / H).clamp(-1, 1)
        grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0)   # (1, H, W, 2)

        # Apply to image (bilinear)
        img_4d = image.unsqueeze(0)
        deformed_img = F.grid_sample(img_4d, grid, mode="bilinear",
                                     align_corners=True).squeeze(0)

        # Apply to label (nearest)
        lbl_4d = label.unsqueeze(0).unsqueeze(0).float()
        deformed_lbl = F.grid_sample(lbl_4d, grid, mode="nearest",
                                     align_corners=True).squeeze().long()

        return {"image": deformed_img, "label": deformed_lbl}


class RandomAffine:
    """Random scale + translate (no rotation — handled separately)."""

    def __init__(
        self,
        scale_range: tuple[float, float] = (0.85, 1.15),
        translate_range: tuple[float, float] = (-0.1, 0.1),
        p: float = 0.5,
    ) -> None:
        self.scale_range = scale_range
        self.translate_range = translate_range
        self.p = p

    def __call__(self, sample: Sample) -> Sample:
        if random.random() >= self.p:
            return sample

        image = sample["image"]
        label = sample["label"]

        scale = random.uniform(*self.scale_range)
        tx    = random.uniform(*self.translate_range)
        ty    = random.uniform(*self.translate_range)

        theta = torch.tensor([[scale, 0.0, tx], [0.0, scale, ty]], dtype=torch.float32)
        grid  = F.affine_grid(theta.unsqueeze(0),
                              image.unsqueeze(0).shape, align_corners=True)

        deformed_img = F.grid_sample(image.unsqueeze(0), grid,
                                     mode="bilinear", align_corners=True).squeeze(0)
        deformed_lbl = F.grid_sample(label.unsqueeze(0).unsqueeze(0).float(),
                                     grid, mode="nearest",
                                     align_corners=True).squeeze().long()

        return {"image": deformed_img, "label": deformed_lbl}


class IntensityJitter:
    """Random brightness, contrast, and gamma augmentation."""

    def __init__(
        self,
        brightness: float = 0.2,
        contrast: float = 0.2,
        gamma_range: tuple[float, float] = (0.7, 1.5),
        p: float = 0.5,
    ) -> None:
        self.brightness = brightness
        self.contrast = contrast
        self.gamma_range = gamma_range
        self.p = p

    def __call__(self, sample: Sample) -> Sample:
        if random.random() >= self.p:
            return sample

        image = sample["image"].clone()

        # Brightness
        image = image + random.uniform(-self.brightness, self.brightness)

        # Contrast
        mean = image.mean()
        image = (image - mean) * random.uniform(1 - self.contrast, 1 + self.contrast) + mean

        # Gamma
        image = image.clamp(0.0, 1.0)
        gamma = random.uniform(*self.gamma_range)
        image = image ** gamma

        return {"image": image.clamp(0.0, 1.0), "label": sample["label"]}


class RandomGaussianNoise:
    def __init__(self, std: float = 0.02, p: float = 0.3) -> None:
        self.std = std
        self.p = p

    def __call__(self, sample: Sample) -> Sample:
        if random.random() < self.p:
            noise = torch.randn_like(sample["image"]) * self.std
            sample["image"] = (sample["image"] + noise).clamp(0.0, 1.0)
        return sample


class RandomGaussianBlur:
    """Approximate Gaussian blur via average pooling."""

    def __init__(self, kernel_sizes: list[int] | None = None, p: float = 0.2) -> None:
        self.kernel_sizes = kernel_sizes or [3, 5]
        self.p = p

    def __call__(self, sample: Sample) -> Sample:
        if random.random() < self.p:
            k = random.choice(self.kernel_sizes)
            img = sample["image"].unsqueeze(0)
            img = F.avg_pool2d(img, kernel_size=k, stride=1, padding=k // 2)
            sample["image"] = img.squeeze(0)
        return sample


class Normalize:
    """Normalise image to zero mean / unit std per sample."""

    def __call__(self, sample: Sample) -> Sample:
        image = sample["image"]
        mean  = image.mean()
        std   = image.std().clamp(min=1e-6)
        sample["image"] = (image - mean) / std
        return sample


class Resize:
    """Resize image and label to a fixed spatial size."""

    def __init__(self, size: int | tuple[int, int] = 224) -> None:
        self.size: tuple[int, int] = (size, size) if isinstance(size, int) else size

    def __call__(self, sample: Sample) -> Sample:
        image = F.interpolate(
            sample["image"].unsqueeze(0),
            size=self.size, mode="bilinear", align_corners=False,
        ).squeeze(0)
        label = F.interpolate(
            sample["label"].unsqueeze(0).unsqueeze(0).float(),
            size=self.size, mode="nearest",
        ).squeeze().long()
        return {"image": image, "label": label}


class Compose:
    def __init__(self, transforms: list[Transform]) -> None:
        self.transforms = transforms

    def __call__(self, sample: Sample) -> Sample:
        for t in self.transforms:
            sample = t(sample)
        return sample


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_train_transforms(img_size: int = 224) -> Compose:
    """Heavy augmentation pipeline for training."""
    return Compose([
        Resize(img_size),
        RandomHorizontalFlip(p=0.5),
        RandomVerticalFlip(p=0.5),
        RandomRotation90(p=0.5),
        RandomElasticDeformation(alpha=34.0, sigma=4.0, p=0.3),
        RandomAffine(scale_range=(0.85, 1.15), translate_range=(-0.1, 0.1), p=0.5),
        IntensityJitter(brightness=0.2, contrast=0.2, p=0.5),
        RandomGaussianNoise(std=0.02, p=0.3),
        RandomGaussianBlur(p=0.2),
        Normalize(),
    ])


def get_val_transforms(img_size: int = 224) -> Compose:
    """Minimal pipeline for validation and testing (no random augmentation)."""
    return Compose([
        Resize(img_size),
        Normalize(),
    ])