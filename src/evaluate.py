"""
Evaluation metrics for medical image segmentation.

Metrics implemented:
  - Dice coefficient (per-class and mean)
  - Hausdorff distance (95th percentile)
  - Per-class IoU (Intersection over Union)

All metrics operate on numpy arrays for compatibility with
standard medical imaging evaluation pipelines.
"""

import logging
from typing import Optional

import numpy as np
import torch

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Per-sample metric functions
# ---------------------------------------------------------------------------

def dice_coefficient(
    pred: np.ndarray,
    target: np.ndarray,
    num_classes: int,
    smooth: float = 1e-6,
) -> np.ndarray:
    """
    Compute per-class Dice coefficient.

    Args:
        pred:        (H, W) predicted class labels (int)
        target:      (H, W) ground-truth class labels (int)
        num_classes: total number of classes
        smooth:      smoothing to avoid division by zero

    Returns:
        dice: (num_classes,) array, NaN for absent classes
    """
    dice = np.full(num_classes, np.nan, dtype=np.float64)
    for c in range(num_classes):
        pred_c   = pred   == c
        target_c = target == c
        if not target_c.any():
            continue                                    # class absent — skip
        intersection = (pred_c & target_c).sum()
        denom        = pred_c.sum() + target_c.sum()
        dice[c]      = (2.0 * intersection + smooth) / (denom + smooth)
    return dice


def iou_score(
    pred: np.ndarray,
    target: np.ndarray,
    num_classes: int,
    smooth: float = 1e-6,
) -> np.ndarray:
    """Per-class IoU. Returns NaN for absent classes."""
    iou = np.full(num_classes, np.nan, dtype=np.float64)
    for c in range(num_classes):
        pred_c   = pred   == c
        target_c = target == c
        if not target_c.any():
            continue
        inter = (pred_c & target_c).sum()
        union = (pred_c | target_c).sum()
        iou[c] = (inter + smooth) / (union + smooth)
    return iou


def hausdorff_distance_95(
    pred: np.ndarray,
    target: np.ndarray,
    num_classes: int,
) -> np.ndarray:
    """
    95th-percentile Hausdorff distance per class (in pixels).

    Falls back gracefully if scipy is not installed.
    Returns NaN for absent or empty predicted classes.
    """
    try:
        from scipy.ndimage import distance_transform_edt  # type: ignore[import]
    except ImportError:
        logger.warning("scipy not installed — Hausdorff distance unavailable.")
        return np.full(num_classes, np.nan)

    hd95 = np.full(num_classes, np.nan, dtype=np.float64)
    for c in range(num_classes):
        pred_c   = pred   == c
        target_c = target == c
        if not target_c.any() or not pred_c.any():
            continue
        # Distance from each pred boundary point to nearest target point
        dt_target = distance_transform_edt(~target_c)
        dt_pred   = distance_transform_edt(~pred_c)
        # Symmetric surface distances
        pred_boundary   = pred_c   & ~_erode(pred_c)
        target_boundary = target_c & ~_erode(target_c)
        d_pt = dt_target[pred_boundary]
        d_tp = dt_pred[target_boundary]
        if d_pt.size == 0 or d_tp.size == 0:
            continue
        all_distances = np.concatenate([d_pt, d_tp])
        hd95[c] = float(np.percentile(all_distances, 95))
    return hd95


def _erode(mask: np.ndarray) -> np.ndarray:
    """Simple 3×3 erosion for boundary extraction."""
    from scipy.ndimage import binary_erosion  # type: ignore[import]
    return binary_erosion(mask)


# ---------------------------------------------------------------------------
# Evaluator class — accumulates metrics across batches
# ---------------------------------------------------------------------------

class Evaluator:
    """
    Accumulates per-sample metrics across an entire val/test set
    and returns aggregate statistics.

    Usage::

        evaluator = Evaluator(num_classes=9)
        for batch in dataloader:
            logits = model(batch["image"])
            evaluator.update(logits, batch["label"])
        results = evaluator.compute()
    """

    def __init__(
        self,
        num_classes: int,
        compute_hausdorff: bool = True,
        class_names: Optional[list[str]] = None,
    ) -> None:
        self.num_classes       = num_classes
        self.compute_hausdorff = compute_hausdorff
        self.class_names       = class_names or [f"class_{i}" for i in range(num_classes)]
        self.reset()

    def reset(self) -> None:
        self._dice_list:  list[np.ndarray] = []
        self._iou_list:   list[np.ndarray] = []
        self._hd95_list:  list[np.ndarray] = []
        self._n_samples = 0

    def update(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> None:
        """
        Args:
            logits:  (B, C, H, W) raw model outputs
            targets: (B, H, W)    integer ground-truth labels
        """
        preds = logits.argmax(dim=1).cpu().numpy()      # (B, H, W)
        gts   = targets.cpu().numpy()                   # (B, H, W)

        for pred, gt in zip(preds, gts):
            self._dice_list.append(dice_coefficient(pred, gt, self.num_classes))
            self._iou_list.append(iou_score(pred, gt, self.num_classes))
            if self.compute_hausdorff:
                self._hd95_list.append(hausdorff_distance_95(pred, gt, self.num_classes))
            self._n_samples += 1

    def compute(self) -> dict[str, float | dict[str, float]]:
        """
        Return aggregate metrics dict::

            {
                "mean_dice":      0.92,
                "mean_iou":       0.87,
                "mean_hd95":      3.14,
                "per_class_dice": {"class_0": 0.95, ...},
                "per_class_iou":  {"class_0": 0.91, ...},
                "per_class_hd95": {"class_0": 2.10, ...},
                "n_samples":      200,
            }
        """
        if self._n_samples == 0:
            return {"mean_dice": 0.0, "mean_iou": 0.0, "n_samples": 0}

        dice_arr = np.nanmean(np.stack(self._dice_list, axis=0), axis=0)  # (C,)
        iou_arr  = np.nanmean(np.stack(self._iou_list,  axis=0), axis=0)

        per_class_dice = {self.class_names[c]: float(dice_arr[c]) for c in range(self.num_classes)}
        per_class_iou  = {self.class_names[c]: float(iou_arr[c])  for c in range(self.num_classes)}

        result: dict[str, float | dict[str, float]] = {
            "mean_dice":      float(np.nanmean(dice_arr)),
            "mean_iou":       float(np.nanmean(iou_arr)),
            "per_class_dice": per_class_dice,
            "per_class_iou":  per_class_iou,
            "n_samples":      float(self._n_samples),
        }

        if self._hd95_list:
            hd95_arr = np.nanmean(np.stack(self._hd95_list, axis=0), axis=0)
            result["mean_hd95"]      = float(np.nanmean(hd95_arr))
            result["per_class_hd95"] = {
                self.class_names[c]: float(hd95_arr[c]) for c in range(self.num_classes)
            }

        return result

    def log_results(self, results: dict[str, float | dict[str, float]]) -> None:
        """Pretty-print evaluation results to the logger."""
        logger.info("=" * 55)
        logger.info("Evaluation Results  (n=%d)", int(results.get("n_samples", 0)))
        logger.info("  Mean Dice : %.4f", results.get("mean_dice", 0.0))
        logger.info("  Mean IoU  : %.4f", results.get("mean_iou",  0.0))
        if "mean_hd95" in results:
            logger.info("  Mean HD95 : %.2f px", results["mean_hd95"])
        logger.info("-" * 55)
        per_dice = results.get("per_class_dice", {})
        if isinstance(per_dice, dict):
            for name, val in per_dice.items():
                logger.info("  %-20s Dice=%.4f", name, val)
        logger.info("=" * 55)
