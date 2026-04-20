"""
Utility functions.

  - set_seed:           reproducible experiments
  - count_parameters:   model size inspection
  - save/load_checkpoint: training state persistence
  - AttentionVisualizer: saliency maps and attention rollout
"""

import logging
import random
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def set_seed(seed: int = 42) -> None:
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------------------
# Model inspection
# ---------------------------------------------------------------------------

def count_parameters(model: nn.Module) -> dict[str, int]:
    """Return total and trainable parameter counts."""
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(
        "Parameters — total: %s  trainable: %s",
        f"{total:,}", f"{trainable:,}",
    )
    return {"total": total, "trainable": trainable}


# ---------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------

def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metrics: dict[str, float],
    path: str,
) -> None:
    """Save model + optimiser state to disk."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch":      epoch,
            "model_state_dict":     model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "metrics":    metrics,
        },
        path,
    )
    logger.debug("Checkpoint saved → %s", path)


def load_checkpoint(
    model: nn.Module,
    path: str,
    optimizer: Optional[torch.optim.Optimizer] = None,
    device: torch.device | None = None,
) -> dict[str, object]:
    """
    Load checkpoint from ``path`` into ``model`` (and optionally ``optimizer``).

    Returns the full checkpoint dict (includes epoch and metrics).
    """
    if device is None:
        device = torch.device("cpu")
    ckpt: dict[str, object] = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])      # type: ignore[arg-type]
    if optimizer is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])  # type: ignore[arg-type]
    logger.info("Loaded checkpoint from %s (epoch %s)", path, ckpt.get("epoch"))
    return ckpt


# ---------------------------------------------------------------------------
# Attention visualisation
# ---------------------------------------------------------------------------

class AttentionVisualizer:
    """
    Extract and visualise attention maps from Swin Transformer blocks.

    Uses attention rollout to propagate attention through all layers,
    producing a single spatial attention map per input image that
    highlights which patches the model focuses on.

    Usage::

        viz = AttentionVisualizer(model)
        rollout = viz.attention_rollout(image_tensor)   # (H, W) numpy array
        viz.plot_attention(image, rollout, save_path="attn.png")
    """

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self._hooks: list[torch.utils.hooks.RemovableHook] = []
        self._attn_maps: list[torch.Tensor] = []

    def _register_hooks(self) -> None:
        """Register forward hooks on all WindowAttention modules."""
        self._attn_maps.clear()
        from .model import WindowAttention

        def hook_fn(module: nn.Module, inp: tuple, out: torch.Tensor) -> None:  # noqa: ARG001
            # Capture softmax attention weights — recompute inside hook
            # because forward() only returns the projected output
            B_, N, C = inp[0].shape
            qkv = module.qkv(inp[0]).reshape(B_, N, 3, module.num_heads, C // module.num_heads)
            q, k = qkv[:, :, 0], qkv[:, :, 1]
            q = q.permute(0, 2, 1, 3) * module.scale
            k = k.permute(0, 2, 1, 3)
            attn = torch.softmax(q @ k.transpose(-2, -1), dim=-1)
            self._attn_maps.append(attn.detach().cpu().mean(dim=1))  # avg heads

        for m in self.model.modules():
            if isinstance(m, WindowAttention):
                handle = m.register_forward_hook(hook_fn)
                self._hooks.append(handle)

    def _remove_hooks(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    @torch.no_grad()
    def attention_rollout(self, x: torch.Tensor) -> np.ndarray:
        """
        Compute attention rollout for a single image.

        Args:
            x: (1, C, H, W) input tensor

        Returns:
            rollout: (H', W') normalised attention map (H' = H/patch_size)
        """
        self._register_hooks()
        self.model.eval()
        _ = self.model(x)
        self._remove_hooks()

        if not self._attn_maps:
            logger.warning("No attention maps captured.")
            return np.zeros((1, 1))

        # Rollout: multiply attention matrices across layers
        rollout = self._attn_maps[0]                # (B*nW, N, N)
        for attn in self._attn_maps[1:]:
            # Align batch dims (different layers may have different nW)
            min_b = min(rollout.shape[0], attn.shape[0])
            rollout = rollout[:min_b] @ attn[:min_b]

        # Average over windows and batch
        rollout = rollout.mean(dim=0)               # (N, N)
        # Take CLS-like: mean attention received by each token
        attn_map = rollout.mean(dim=0)              # (N,)

        # Reshape to spatial grid
        n_tokens = attn_map.shape[0]
        side = int(n_tokens ** 0.5)
        if side * side != n_tokens:
            side = int(np.ceil(n_tokens ** 0.5))
            attn_map = torch.cat([attn_map, attn_map.new_zeros(side * side - n_tokens)])

        attn_map = attn_map.reshape(side, side).numpy()
        attn_map = (attn_map - attn_map.min()) / (attn_map.max() - attn_map.min() + 1e-8)
        return attn_map

    def plot_attention(
        self,
        image: np.ndarray,
        rollout: np.ndarray,
        save_path: Optional[str] = None,
        alpha: float = 0.5,
    ) -> None:
        """
        Overlay attention rollout on the input image.

        Args:
            image:     (H, W) or (H, W, C) original image (float [0,1])
            rollout:   (H', W') attention map from ``attention_rollout``
            save_path: If given, save figure to this path.
            alpha:     Blending weight for the attention overlay.
        """
        try:
            import matplotlib.pyplot as plt
            from PIL import Image as PILImage
        except ImportError:
            logger.warning("matplotlib / Pillow not installed — skipping plot.")
            return

        H, W = image.shape[:2]
        # Upsample attention map to image resolution
        attn_pil = PILImage.fromarray((rollout * 255).astype(np.uint8))
        attn_up  = np.array(attn_pil.resize((W, H), PILImage.BILINEAR)) / 255.0

        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        axes[0].imshow(image, cmap="gray" if image.ndim == 2 else None)
        axes[0].set_title("Input image")
        axes[0].axis("off")

        axes[1].imshow(attn_up, cmap="hot")
        axes[1].set_title("Attention rollout")
        axes[1].axis("off")

        overlay = image if image.ndim == 2 else image.mean(-1)
        axes[2].imshow(overlay, cmap="gray")
        axes[2].imshow(attn_up, cmap="hot", alpha=alpha)
        axes[2].set_title("Overlay")
        axes[2].axis("off")

        plt.tight_layout()
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            logger.info("Attention plot saved → %s", save_path)
        else:
            plt.show()
        plt.close(fig)
