"""
Trainer for Swin-UNet segmentation model.

Features:
  - Mixed-precision training (AMP) via torch.cuda.amp
  - Gradient checkpointing to fit within 16 GB GPU memory
  - Cosine annealing LR schedule with linear warm-up
  - Gradient clipping
  - Best-model checkpointing by mean Dice
  - Structured per-epoch logging
"""

import logging
import time
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast  # type: ignore[attr-defined]
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader

from .evaluate import Evaluator
from .losses import DiceCELoss
from .utils import save_checkpoint

logger = logging.getLogger(__name__)


class Trainer:
    """
    Encapsulates the full training loop.

    Args:
        model:          SwinUNet (or any nn.Module with matching I/O).
        train_loader:   DataLoader for training set.
        val_loader:     DataLoader for validation set.
        num_classes:    Number of segmentation classes.
        device:         torch.device to train on.
        lr:             Peak learning rate. Default 1e-4.
        weight_decay:   AdamW weight decay. Default 1e-4.
        epochs:         Total training epochs. Default 150.
        warmup_epochs:  Linear warm-up epochs. Default 10.
        grad_clip:      Max gradient norm. Default 1.0.
        use_amp:        Enable automatic mixed precision. Default True.
        checkpoint_dir: Directory to save best model checkpoints.
        class_weights:  Optional (num_classes,) tensor for loss weighting.
        class_names:    Optional list of class name strings.
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,  # type: ignore[type-arg]
        val_loader: DataLoader,    # type: ignore[type-arg]
        num_classes: int,
        device: torch.device,
        lr: float = 1e-4,
        weight_decay: float = 1e-4,
        epochs: int = 150,
        warmup_epochs: int = 10,
        grad_clip: float = 1.0,
        use_amp: bool = True,
        checkpoint_dir: str = "checkpoints",
        class_weights: Optional[torch.Tensor] = None,
        class_names: Optional[list[str]] = None,
    ) -> None:
        self.model         = model.to(device)
        self.train_loader  = train_loader
        self.val_loader    = val_loader
        self.num_classes   = num_classes
        self.device        = device
        self.epochs        = epochs
        self.grad_clip     = grad_clip
        self.use_amp       = use_amp and device.type == "cuda"
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self.criterion = DiceCELoss(
            num_classes=num_classes,
            class_weights=class_weights,
        )
        self.optimizer = AdamW(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )

        # Cosine annealing with linear warm-up
        warmup = LinearLR(
            self.optimizer,
            start_factor=0.01,
            end_factor=1.0,
            total_iters=warmup_epochs,
        )
        cosine = CosineAnnealingLR(
            self.optimizer,
            T_max=max(1, epochs - warmup_epochs),
            eta_min=lr * 1e-3,
        )
        self.scheduler = SequentialLR(
            self.optimizer,
            schedulers=[warmup, cosine],
            milestones=[warmup_epochs],
        )

        self.scaler: Optional[GradScaler] = GradScaler() if self.use_amp else None

        self.evaluator = Evaluator(
            num_classes=num_classes,
            class_names=class_names,
        )

        self.best_dice: float = 0.0
        self.history:   list[dict[str, float]] = []

    # ------------------------------------------------------------------
    # Training epoch
    # ------------------------------------------------------------------

    def _train_epoch(self, epoch: int) -> dict[str, float]:
        self.model.train()
        total_loss = total_dice = total_ce = 0.0
        n_batches  = len(self.train_loader)
        t0 = time.perf_counter()

        for batch in self.train_loader:
            images  = batch["image"].to(self.device, non_blocking=True)
            targets = batch["label"].to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)

            if self.use_amp and self.scaler is not None:
                with autocast():
                    logits = self.model(images)
                    loss, dice_l, ce_l = self.criterion(logits, targets)
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                logits = self.model(images)
                loss, dice_l, ce_l = self.criterion(logits, targets)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.optimizer.step()

            total_loss += loss.item()
            total_dice += dice_l.item()
            total_ce   += ce_l.item()

        elapsed = time.perf_counter() - t0
        lr_now  = self.optimizer.param_groups[0]["lr"]

        metrics = {
            "train_loss": total_loss / n_batches,
            "train_dice_loss": total_dice / n_batches,
            "train_ce_loss":   total_ce   / n_batches,
            "lr": lr_now,
            "epoch_time_s": elapsed,
        }
        logger.info(
            "Epoch %3d | train_loss=%.4f  dice=%.4f  ce=%.4f  lr=%.2e  (%.1fs)",
            epoch,
            metrics["train_loss"],
            metrics["train_dice_loss"],
            metrics["train_ce_loss"],
            lr_now,
            elapsed,
        )
        return metrics

    # ------------------------------------------------------------------
    # Validation epoch
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _val_epoch(self, epoch: int) -> dict[str, float]:
        self.model.eval()
        total_loss = 0.0
        n_batches  = len(self.val_loader)
        self.evaluator.reset()

        for batch in self.val_loader:
            images  = batch["image"].to(self.device,  non_blocking=True)
            targets = batch["label"].to(self.device, non_blocking=True)

            logits = self.model(images)
            loss, _, _ = self.criterion(logits, targets)
            total_loss += loss.item()
            self.evaluator.update(logits, targets)

        results = self.evaluator.compute()
        mean_dice = float(results.get("mean_dice", 0.0))
        mean_iou  = float(results.get("mean_iou",  0.0))

        metrics = {
            "val_loss":      total_loss / n_batches,
            "val_mean_dice": mean_dice,
            "val_mean_iou":  mean_iou,
        }
        if "mean_hd95" in results:
            metrics["val_mean_hd95"] = float(results["mean_hd95"])

        logger.info(
            "Epoch %3d | val_loss=%.4f   mean_dice=%.4f  mean_iou=%.4f",
            epoch,
            metrics["val_loss"],
            mean_dice,
            mean_iou,
        )
        return metrics

    # ------------------------------------------------------------------
    # Full training loop
    # ------------------------------------------------------------------

    def train(self) -> list[dict[str, float]]:
        """
        Run the full training loop for ``self.epochs`` epochs.

        Returns:
            List of per-epoch metric dicts (train + val combined).
        """
        logger.info(
            "Starting training: %d epochs, device=%s, AMP=%s",
            self.epochs, self.device, self.use_amp,
        )

        for epoch in range(1, self.epochs + 1):
            train_metrics = self._train_epoch(epoch)
            val_metrics   = self._val_epoch(epoch)
            self.scheduler.step()

            combined = {**train_metrics, **val_metrics, "epoch": epoch}
            self.history.append(combined)

            # Save best checkpoint
            if val_metrics["val_mean_dice"] > self.best_dice:
                self.best_dice = val_metrics["val_mean_dice"]
                save_checkpoint(
                    model=self.model,
                    optimizer=self.optimizer,
                    epoch=epoch,
                    metrics=val_metrics,
                    path=str(self.checkpoint_dir / "best_model.pth"),
                )
                logger.info(
                    "  ✓ New best model saved (dice=%.4f)", self.best_dice
                )

            # Periodic checkpoint every 10 epochs
            if epoch % 10 == 0:
                save_checkpoint(
                    model=self.model,
                    optimizer=self.optimizer,
                    epoch=epoch,
                    metrics=val_metrics,
                    path=str(self.checkpoint_dir / f"checkpoint_epoch{epoch:03d}.pth"),
                )

        logger.info("Training complete. Best val Dice: %.4f", self.best_dice)
        return self.history
