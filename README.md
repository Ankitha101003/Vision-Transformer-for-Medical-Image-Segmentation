# Vision Transformer for Medical Image Segmentation

A Swin-UNet implementation for multi-class organ segmentation, inspired by [Swin-Unet (Cao et al., 2021)](https://arxiv.org/abs/2105.05537). Built for the Medical Segmentation Decathlon benchmark.

---

## Architecture

```
Input (B, 1, 224, 224)
        │
   Patch Embed (4×4, dim=96)
        │
  ┌─────┴─────────────────────────────────────────┐
  │          Swin Transformer Encoder              │
  │  Stage 1 (96d,  2 blocks)  ──── skip 1        │
  │  Stage 2 (192d, 2 blocks)  ──── skip 2        │
  │  Stage 3 (384d, 6 blocks)  ──── skip 3        │
  │  Stage 4 (768d, 2 blocks)  [bottleneck]       │
  └─────┬─────────────────────────────────────────┘
        │
  ┌─────┴─────────────────────────────────────────┐
  │          Swin Transformer Decoder              │
  │  Patch Expand + concat skip 3                  │
  │  Patch Expand + concat skip 2                  │
  │  Patch Expand + concat skip 1                  │
  └─────┬─────────────────────────────────────────┘
        │
  Final 4× Patch Expand
        │
  Segmentation Head (1×1 Conv)
        │
Output (B, num_classes, 224, 224)
```

**Key features:**
- Window-based multi-head self-attention (W-MSA / SW-MSA) with relative position bias
- Mixed-precision training (AMP) — fits in 16 GB GPU
- Gradient checkpointing for memory efficiency
- Cosine annealing LR with linear warm-up
- Combined Dice + Cross-Entropy loss for class imbalance
- Attention rollout visualisation

---

## Project Structure

```
vit_segmentation/
├── src/
│   ├── model.py        # Swin-UNet architecture
│   ├── dataset.py      # SegmentationDataset (NIfTI / NumPy)
│   ├── transforms.py   # Augmentation pipeline
│   ├── losses.py       # DiceLoss + DiceCELoss
│   ├── evaluate.py     # Dice / IoU / HD95 metrics + Evaluator
│   ├── trainer.py      # Training loop (AMP, checkpointing, LR schedule)
│   └── utils.py        # Seed, checkpoint I/O, AttentionVisualizer
├── tests/
│   └── test_vit_segmentation.py
├── train.py            # Training entrypoint
├── evaluate.py         # Evaluation entrypoint
├── generate_sample_data.py
├── setup.py
├── requirements.txt
└── conftest.py
```

---

## Quick Start

```bash
# 1. Install
pip install -e ".[dev]"

# 2. Generate synthetic data (no real dataset needed for testing)
python generate_sample_data.py --n 200 --classes 9

# 3. Train
python train.py --data_root data/processed --num_classes 9 --epochs 50

# 4. Evaluate
python evaluate.py \
    --checkpoint checkpoints/best_model.pth \
    --data_root  data/processed \
    --num_classes 9

# 5. Run tests
pytest tests/ -v
```

---

## Training Options

```
python train.py [OPTIONS]

  --data_root PATH      Dataset root (must contain images/ and labels/)
  --num_classes INT     Number of segmentation classes (default: 9)
  --img_size INT        Input image size (default: 224)
  --embed_dim INT       Base embedding dim (default: 96)
  --epochs INT          Training epochs (default: 150)
  --batch_size INT      Batch size (default: 4)
  --lr FLOAT            Peak learning rate (default: 1e-4)
  --warmup_epochs INT   LR warm-up epochs (default: 10)
  --use_checkpoint      Enable gradient checkpointing (saves ~40% memory)
  --no_amp              Disable mixed precision (for CPU / older GPUs)
```

---

## Using Real Medical Data (Decathlon)

1. Download a task from [medicaldecathlon.com](http://medicaldecathlon.com)
2. Convert 3D NIfTI volumes to 2D axial slices using MONAI:

```python
pip install monai nibabel

python scripts/preprocess_decathlon.py \
    --task_dir /path/to/Task09_Spleen \
    --out_dir  data/processed
```

3. Train as normal:
```bash
python train.py --data_root data/processed --num_classes 2
```

---

## Metrics

| Metric | Description |
|--------|-------------|
| **Dice** | 2×\|P∩G\| / (\|P\|+\|G\|) — primary segmentation metric |
| **IoU** | \|P∩G\| / \|P∪G\| — Jaccard index |
| **HD95** | 95th-percentile Hausdorff distance (pixels) — boundary accuracy |

---

## Memory Requirements

| Config | GPU Memory |
|--------|-----------|
| embed_dim=96, no checkpointing | ~14 GB |
| embed_dim=96, with `--use_checkpoint` | ~9 GB |
| embed_dim=48, with `--use_checkpoint` | ~5 GB |

---

## Tech Stack

`Python 3.10+` · `PyTorch 2.1+` · `NumPy`

Optional: `MONAI` · `nibabel` · `scipy` · `matplotlib` · `wandb`
