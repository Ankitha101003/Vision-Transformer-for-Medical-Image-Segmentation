"""
Loss functions for medical image segmentation.

DiceCELoss: weighted combination of Dice loss + Cross-Entropy loss.
  - Dice loss handles class imbalance (small organs vs large background)
  - Cross-entropy provides stable gradients throughout training
  - Weighted sum is the standard approach for medical segmentation
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """
    Soft Dice loss for multi-class segmentation.

    Computes per-class Dice coefficient and averages across classes,
    optionally weighted by class frequency.
    """

    def __init__(
        self,
        num_classes: int,
        smooth: float = 1e-5,
        weight: Optional[torch.Tensor] = None,
        ignore_index: int = -1,
    ) -> None:
        super().__init__()
        self.num_classes  = num_classes
        self.smooth       = smooth
        self.weight       = weight          # (num_classes,) or None
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits:  (B, C, H, W) raw model output
            targets: (B, H, W)    integer class labels

        Returns:
            Scalar Dice loss.
        """
        probs = F.softmax(logits, dim=1)                   # (B, C, H, W)

        # One-hot encode targets: (B, H, W) → (B, C, H, W)
        B, C, H, W = probs.shape
        targets_oh = F.one_hot(targets.clamp(min=0), num_classes=C)  # (B, H, W, C)
        targets_oh = targets_oh.permute(0, 3, 1, 2).float()           # (B, C, H, W)

        # Mask ignored pixels
        if self.ignore_index >= 0:
            mask = (targets != self.ignore_index).unsqueeze(1).float()
            probs    = probs    * mask
            targets_oh = targets_oh * mask

        # Dice per class: sum over (B, H, W)
        dims = (0, 2, 3)
        intersection = (probs * targets_oh).sum(dim=dims)   # (C,)
        cardinality  = (probs + targets_oh).sum(dim=dims)   # (C,)
        dice_per_class = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)

        # Only average over classes present in ground truth
        # (use targets_oh sum, not cardinality, since softmax probs are never truly 0)
        target_sum = targets_oh.sum(dim=dims)               # (C,) — pure GT counts
        present = target_sum > 0                            # (C,) bool mask

        if self.weight is not None:
            w = self.weight.to(logits.device)
            w_present = w * present.float()
            denom = w_present.sum().clamp(min=1e-8)
            return 1.0 - (dice_per_class * w_present).sum() / denom

        if present.any():
            return 1.0 - dice_per_class[present].mean()
        return 1.0 - dice_per_class.mean()


class DiceCELoss(nn.Module):
    """
    Combined Dice + Cross-Entropy loss.

    loss = dice_weight * DiceLoss + ce_weight * CrossEntropyLoss

    Args:
        num_classes:  Number of segmentation classes.
        dice_weight:  Weight on Dice component. Default 0.5.
        ce_weight:    Weight on CE component. Default 0.5.
        smooth:       Smoothing factor for Dice. Default 1e-5.
        class_weights: Per-class weights for CE. Shape (num_classes,).
        ignore_index:  Label value to ignore in both losses. Default -1.
    """

    def __init__(
        self,
        num_classes: int,
        dice_weight: float = 0.5,
        ce_weight: float = 0.5,
        smooth: float = 1e-5,
        class_weights: Optional[torch.Tensor] = None,
        ignore_index: int = -1,
    ) -> None:
        super().__init__()
        self.dice_weight = dice_weight
        self.ce_weight   = ce_weight
        self.dice = DiceLoss(
            num_classes=num_classes,
            smooth=smooth,
            weight=class_weights,
            ignore_index=ignore_index,
        )
        self.ce = nn.CrossEntropyLoss(
            weight=class_weights,
            ignore_index=ignore_index if ignore_index >= 0 else -100,
        )

    def forward(
        self, logits: torch.Tensor, targets: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            logits:  (B, C, H, W)
            targets: (B, H, W)

        Returns:
            (total_loss, dice_loss, ce_loss)
        """
        dice_loss = self.dice(logits, targets)
        ce_loss   = self.ce(logits, targets)
        total     = self.dice_weight * dice_loss + self.ce_weight * ce_loss
        return total, dice_loss, ce_loss