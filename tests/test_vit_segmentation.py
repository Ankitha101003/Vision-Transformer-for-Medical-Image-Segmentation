"""
Tests for Swin-UNet segmentation pipeline.
Run:  pytest tests/ -v
"""

import numpy as np
import pytest
import torch

from src.dataset import SegmentationDataset
from src.evaluate import Evaluator, dice_coefficient, iou_score
from src.losses import DiceCELoss, DiceLoss
from src.model import SwinUNet
from src.transforms import (
    IntensityJitter,
    Normalize,
    RandomHorizontalFlip,
    RandomVerticalFlip,
    Resize,
    get_train_transforms,
    get_val_transforms,
)
from src.utils import count_parameters, load_checkpoint, save_checkpoint


# ── Fixtures ──────────────────────────────────────────────────────────────────

IMG_SIZE   = 56    # small size for fast CPU tests
NUM_CLASSES = 4
BATCH       = 2


@pytest.fixture
def sample_batch() -> dict[str, torch.Tensor]:
    return {
        "image": torch.rand(BATCH, 1, IMG_SIZE, IMG_SIZE),
        "label": torch.randint(0, NUM_CLASSES, (BATCH, IMG_SIZE, IMG_SIZE)),
    }


@pytest.fixture
def tiny_model() -> SwinUNet:
    return SwinUNet(
        img_size=IMG_SIZE,
        in_chans=1,
        num_classes=NUM_CLASSES,
        embed_dim=24,           # tiny for CPU speed
        depths=[1, 1, 1, 1],
        num_heads=[1, 2, 4, 8],
        window_size=7,
    )


@pytest.fixture
def sample_dataset(tmp_path):
    """Generate a minimal synthetic dataset."""
    img_dir = tmp_path / "images"
    lbl_dir = tmp_path / "labels"
    img_dir.mkdir()
    lbl_dir.mkdir()
    rng = np.random.default_rng(0)
    for i in range(20):
        fname = f"case_{i:05d}.npy"
        np.save(img_dir / fname, rng.random((IMG_SIZE, IMG_SIZE)).astype(np.float32))
        np.save(lbl_dir / fname, rng.integers(0, NUM_CLASSES, (IMG_SIZE, IMG_SIZE)))
    return tmp_path


# ── Model ─────────────────────────────────────────────────────────────────────

class TestSwinUNet:

    def test_output_shape(self, tiny_model, sample_batch):
        out = tiny_model(sample_batch["image"])
        assert out.shape == (BATCH, NUM_CLASSES, IMG_SIZE, IMG_SIZE)

    def test_output_is_finite(self, tiny_model, sample_batch):
        out = tiny_model(sample_batch["image"])
        assert torch.isfinite(out).all()

    def test_parameter_count_positive(self, tiny_model):
        info = count_parameters(tiny_model)
        assert info["trainable"] > 0
        assert info["total"] >= info["trainable"]

    def test_different_inputs_give_different_outputs(self, tiny_model):
        x1 = torch.rand(1, 1, IMG_SIZE, IMG_SIZE)
        x2 = torch.rand(1, 1, IMG_SIZE, IMG_SIZE)
        assert not torch.allclose(tiny_model(x1), tiny_model(x2))

    def test_gradient_flows(self, tiny_model, sample_batch):
        out = tiny_model(sample_batch["image"])
        loss = out.mean()
        loss.backward()
        grad_norms = [
            p.grad.norm().item()
            for p in tiny_model.parameters()
            if p.grad is not None
        ]
        assert len(grad_norms) > 0
        assert all(np.isfinite(g) for g in grad_norms)


# ── Losses ────────────────────────────────────────────────────────────────────

class TestDiceLoss:

    def test_perfect_prediction_low_loss(self):
        # Perfect logits → near-zero Dice loss
        logits = torch.zeros(1, NUM_CLASSES, 4, 4)
        targets = torch.zeros(1, 4, 4, dtype=torch.long)
        logits[:, 0, :, :] = 10.0           # class 0 is background
        loss = DiceLoss(NUM_CLASSES)(logits, targets)
        assert loss.item() < 0.05

    def test_random_prediction_loss_bounded(self):
        logits  = torch.randn(BATCH, NUM_CLASSES, IMG_SIZE, IMG_SIZE)
        targets = torch.randint(0, NUM_CLASSES, (BATCH, IMG_SIZE, IMG_SIZE))
        loss = DiceLoss(NUM_CLASSES)(logits, targets)
        assert 0.0 <= loss.item() <= 1.0

    def test_loss_decreases_after_update(self):
        model  = torch.nn.Conv2d(1, NUM_CLASSES, 1)
        opt    = torch.optim.SGD(model.parameters(), lr=0.1)
        criterion = DiceLoss(NUM_CLASSES)
        x = torch.rand(1, 1, 8, 8)
        t = torch.zeros(1, 8, 8, dtype=torch.long)
        loss_before = criterion(model(x), t).item()
        for _ in range(5):
            opt.zero_grad()
            criterion(model(x), t).backward()
            opt.step()
        loss_after = criterion(model(x), t).item()
        assert loss_after < loss_before


class TestDiceCELoss:

    def test_returns_three_tensors(self, sample_batch):
        criterion = DiceCELoss(NUM_CLASSES)
        logits = torch.randn(BATCH, NUM_CLASSES, IMG_SIZE, IMG_SIZE)
        total, dice_l, ce_l = criterion(logits, sample_batch["label"])
        assert total.shape == ()
        assert dice_l.shape == ()
        assert ce_l.shape  == ()

    def test_total_is_weighted_sum(self, sample_batch):
        criterion = DiceCELoss(NUM_CLASSES, dice_weight=0.6, ce_weight=0.4)
        logits = torch.randn(BATCH, NUM_CLASSES, IMG_SIZE, IMG_SIZE)
        total, dice_l, ce_l = criterion(logits, sample_batch["label"])
        expected = 0.6 * dice_l + 0.4 * ce_l
        assert torch.isclose(total, expected, atol=1e-5)


# ── Metrics ───────────────────────────────────────────────────────────────────

class TestMetrics:

    def test_dice_perfect_prediction(self):
        pred   = np.zeros((10, 10), dtype=int)
        target = np.zeros((10, 10), dtype=int)
        dice   = dice_coefficient(pred, target, num_classes=NUM_CLASSES)
        assert dice[0] == pytest.approx(1.0, abs=1e-5)

    def test_dice_no_overlap(self):
        pred   = np.zeros((10, 10), dtype=int)
        target = np.ones((10, 10),  dtype=int)
        dice   = dice_coefficient(pred, target, num_classes=NUM_CLASSES)
        assert dice[1] == pytest.approx(0.0, abs=1e-4)

    def test_iou_perfect_prediction(self):
        pred   = np.zeros((10, 10), dtype=int)
        target = np.zeros((10, 10), dtype=int)
        iou    = iou_score(pred, target, num_classes=NUM_CLASSES)
        assert iou[0] == pytest.approx(1.0, abs=1e-5)

    def test_absent_class_is_nan(self):
        pred   = np.zeros((10, 10), dtype=int)
        target = np.zeros((10, 10), dtype=int)
        dice   = dice_coefficient(pred, target, num_classes=NUM_CLASSES)
        # Classes 1..N-1 are absent → NaN
        assert all(np.isnan(dice[c]) for c in range(1, NUM_CLASSES))


class TestEvaluator:

    def test_update_and_compute(self, tiny_model, sample_batch):
        evaluator = Evaluator(NUM_CLASSES, compute_hausdorff=False)
        logits = tiny_model(sample_batch["image"])
        evaluator.update(logits, sample_batch["label"])
        results = evaluator.compute()
        assert "mean_dice" in results
        assert "mean_iou"  in results
        assert 0.0 <= float(results["mean_dice"]) <= 1.0

    def test_reset_clears_state(self, tiny_model, sample_batch):
        evaluator = Evaluator(NUM_CLASSES, compute_hausdorff=False)
        logits = tiny_model(sample_batch["image"])
        evaluator.update(logits, sample_batch["label"])
        evaluator.reset()
        results = evaluator.compute()
        assert results["n_samples"] == 0.0

    def test_per_class_keys_present(self, tiny_model, sample_batch):
        evaluator = Evaluator(NUM_CLASSES, compute_hausdorff=False)
        logits = tiny_model(sample_batch["image"])
        evaluator.update(logits, sample_batch["label"])
        results = evaluator.compute()
        assert "per_class_dice" in results
        assert len(results["per_class_dice"]) == NUM_CLASSES  # type: ignore[arg-type]


# ── Transforms ────────────────────────────────────────────────────────────────

class TestTransforms:

    @pytest.fixture
    def sample(self) -> dict[str, torch.Tensor]:
        return {
            "image": torch.rand(1, IMG_SIZE, IMG_SIZE),
            "label": torch.randint(0, NUM_CLASSES, (IMG_SIZE, IMG_SIZE)),
        }

    def test_resize_changes_spatial_dims(self, sample):
        t = Resize(32)
        out = t(sample)
        assert out["image"].shape == (1, 32, 32)
        assert out["label"].shape == (32, 32)

    def test_hflip_changes_image(self, sample):
        torch.manual_seed(0)
        flipped = RandomHorizontalFlip(p=1.0)(sample)
        assert not torch.equal(flipped["image"], sample["image"])

    def test_vflip_changes_image(self, sample):
        flipped = RandomVerticalFlip(p=1.0)(sample)
        assert not torch.equal(flipped["image"], sample["image"])

    def test_normalize_zero_mean(self, sample):
        out = Normalize()(sample)
        assert abs(out["image"].mean().item()) < 0.5   # roughly centred

    def test_jitter_stays_in_range(self, sample):
        # After jitter image should remain in [0, 1] (it's clamped)
        out = IntensityJitter(p=1.0)(sample)
        assert out["image"].min() >= 0.0
        assert out["image"].max() <= 1.0

    def test_train_transforms_pipeline(self, sample):
        pipeline = get_train_transforms(IMG_SIZE)
        out = pipeline(sample)
        assert out["image"].shape[-2:] == (IMG_SIZE, IMG_SIZE)

    def test_val_transforms_pipeline(self, sample):
        pipeline = get_val_transforms(IMG_SIZE)
        out = pipeline(sample)
        assert out["image"].shape[-2:] == (IMG_SIZE, IMG_SIZE)


# ── Dataset ───────────────────────────────────────────────────────────────────

class TestSegmentationDataset:

    def test_train_split_loads(self, sample_dataset):
        ds = SegmentationDataset(sample_dataset, split="train", num_classes=NUM_CLASSES)
        assert len(ds) > 0

    def test_val_split_disjoint_from_train(self, sample_dataset):
        train_ds = SegmentationDataset(sample_dataset, split="train", num_classes=NUM_CLASSES)
        val_ds   = SegmentationDataset(sample_dataset, split="val",   num_classes=NUM_CLASSES)
        train_names = {p.name for p, _ in train_ds.samples}
        val_names   = {p.name for p, _ in val_ds.samples}
        assert train_names.isdisjoint(val_names)

    def test_sample_shapes(self, sample_dataset):
        ds     = SegmentationDataset(sample_dataset, split="train", num_classes=NUM_CLASSES)
        sample = ds[0]
        assert sample["image"].shape == (1, IMG_SIZE, IMG_SIZE)
        assert sample["label"].shape == (IMG_SIZE, IMG_SIZE)

    def test_missing_image_dir_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            SegmentationDataset(tmp_path / "nonexistent", split="train")

    def test_class_weights_sum_to_one(self, sample_dataset):
        ds = SegmentationDataset(sample_dataset, split="train", num_classes=NUM_CLASSES)
        w  = ds.class_weights()
        assert abs(w.sum().item() - 1.0) < 1e-5


# ── Checkpoint ────────────────────────────────────────────────────────────────

class TestCheckpointing:

    def test_save_and_load_roundtrip(self, tiny_model, tmp_path):
        opt  = torch.optim.AdamW(tiny_model.parameters())
        path = str(tmp_path / "ckpt.pth")
        save_checkpoint(tiny_model, opt, epoch=5, metrics={"val_mean_dice": 0.92}, path=path)

        # Load into a fresh model and compare weights
        model2 = SwinUNet(
            img_size=IMG_SIZE, in_chans=1, num_classes=NUM_CLASSES,
            embed_dim=24, depths=[1,1,1,1], num_heads=[1,2,4,8], window_size=7,
        )
        ckpt = load_checkpoint(model2, path)
        assert ckpt["epoch"] == 5
        assert ckpt["metrics"]["val_mean_dice"] == pytest.approx(0.92)

        # Weights should match
        for (n1, p1), (n2, p2) in zip(
            tiny_model.named_parameters(), model2.named_parameters()
        ):
            assert torch.equal(p1, p2), f"Mismatch at {n1}"
