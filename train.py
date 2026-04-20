#!/usr/bin/env python3
"""
Train Swin-UNet on a medical image segmentation dataset.

Usage:
    python train.py --config configs/default.yaml
    python train.py --data_root data/processed/decathlon --num_classes 9
    python train.py --data_root data/processed --num_classes 4 --epochs 50 --no_amp
"""

import argparse
import json
import logging
import logging.handlers
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.dataset import SegmentationDataset
from src.model import SwinUNet
from src.trainer import Trainer
from src.utils import count_parameters, set_seed


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def setup_logging(log_dir: str = "logs") -> None:
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter(
        "%(asctime)s [%(levelname)-8s] %(name)s — %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)

    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)

    fh = logging.handlers.RotatingFileHandler(
        f"{log_dir}/train.log", maxBytes=10 * 1024 * 1024, backupCount=3
    )
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)

    root.addHandler(ch)
    root.addHandler(fh)


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train Swin-UNet for medical image segmentation.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # Data
    p.add_argument("--data_root",   default="data/processed", help="Dataset root directory.")
    p.add_argument("--num_classes", type=int, default=9,       help="Number of segmentation classes.")
    p.add_argument("--img_size",    type=int, default=224,     help="Input image size (square).")
    p.add_argument("--in_chans",    type=int, default=1,       help="Input channels (1=grayscale).")

    # Model
    p.add_argument("--embed_dim",   type=int, default=96,  help="Base embedding dimension.")
    p.add_argument("--window_size", type=int, default=7,   help="Attention window size.")
    p.add_argument("--use_checkpoint", action="store_true", help="Enable gradient checkpointing.")

    # Training
    p.add_argument("--epochs",        type=int,   default=150,  help="Total training epochs.")
    p.add_argument("--batch_size",    type=int,   default=4,    help="Batch size per GPU.")
    p.add_argument("--lr",            type=float, default=1e-4, help="Peak learning rate.")
    p.add_argument("--weight_decay",  type=float, default=1e-4, help="AdamW weight decay.")
    p.add_argument("--warmup_epochs", type=int,   default=10,   help="LR warm-up epochs.")
    p.add_argument("--grad_clip",     type=float, default=1.0,  help="Max gradient norm.")
    p.add_argument("--no_amp",        action="store_true",      help="Disable mixed precision.")
    p.add_argument("--num_workers",   type=int,   default=4,    help="DataLoader workers.")

    # I/O
    p.add_argument("--checkpoint_dir", default="checkpoints",  help="Where to save checkpoints.")
    p.add_argument("--log_dir",        default="logs",         help="Where to save logs.")
    p.add_argument("--seed",           type=int, default=42,   help="Random seed.")

    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    setup_logging(args.log_dir)
    logger = logging.getLogger("train")
    set_seed(args.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else
        "mps"  if torch.backends.mps.is_available() else
        "cpu"
    )
    logger.info("Device: %s", device)
    logger.info("Config: %s", vars(args))

    # ------------------------------------------------------------------
    # Datasets & loaders
    # ------------------------------------------------------------------
    from src.transforms import get_train_transforms, get_val_transforms

    train_ds = SegmentationDataset(
        root=args.data_root,
        split="train",
        transforms=get_train_transforms(args.img_size),
        num_classes=args.num_classes,
    )
    val_ds = SegmentationDataset(
        root=args.data_root,
        split="val",
        transforms=get_val_transforms(args.img_size),
        num_classes=args.num_classes,
    )

    logger.info("Train: %d samples | Val: %d samples", len(train_ds), len(val_ds))

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------
    model = SwinUNet(
        img_size=args.img_size,
        in_chans=args.in_chans,
        num_classes=args.num_classes,
        embed_dim=args.embed_dim,
        window_size=args.window_size,
        use_checkpoint=args.use_checkpoint,
    )
    param_info = count_parameters(model)
    logger.info(
        "SwinUNet — trainable params: %s", f"{param_info['trainable']:,}"
    )

    # Optional: compute class weights for imbalanced segmentation
    try:
        class_weights = train_ds.class_weights().to(device)
        logger.info("Class weights: %s", class_weights.tolist())
    except Exception:
        class_weights = None

    # ------------------------------------------------------------------
    # Trainer
    # ------------------------------------------------------------------
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        num_classes=args.num_classes,
        device=device,
        lr=args.lr,
        weight_decay=args.weight_decay,
        epochs=args.epochs,
        warmup_epochs=args.warmup_epochs,
        grad_clip=args.grad_clip,
        use_amp=not args.no_amp,
        checkpoint_dir=args.checkpoint_dir,
        class_weights=class_weights,
    )

    history = trainer.train()

    # Save training history as JSON
    history_path = Path(args.log_dir) / "history.json"
    with history_path.open("w") as f:
        json.dump(history, f, indent=2)
    logger.info("Training history saved → %s", history_path)


if __name__ == "__main__":
    main()
