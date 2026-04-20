"""
Swin-UNet: Swin Transformer based U-Net for medical image segmentation.

Architecture inspired by:
  "Swin-Unet: Unet-like Pure Transformer for Medical Image Segmentation"
  Cao et al., 2021 — https://arxiv.org/abs/2105.05537

Key design choices:
  - Swin Transformer encoder with hierarchical patch merging
  - Symmetric decoder with patch expanding (upsample BEFORE skip concat)
  - Skip connections between encoder and decoder at each resolution
  - Mixed-precision (AMP) compatible throughout
  - Gradient checkpointing support to fit in 16 GB GPU memory
"""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _to_2tuple(x: int | tuple[int, int]) -> tuple[int, int]:
    return x if isinstance(x, tuple) else (x, x)


def _window_partition(x: torch.Tensor, window_size: int) -> torch.Tensor:
    """Partition (B, H, W, C) into windows (nW*B, M, M, C).
    H and W must be multiples of window_size — caller is responsible for padding.
    """
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)


def _window_reverse(windows: torch.Tensor, window_size: int, H: int, W: int) -> torch.Tensor:
    """Reverse window partition: (nW*B, M, M, C) → (B, H, W, C)."""
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)


def _pad_to_multiple(x: torch.Tensor, window_size: int) -> tuple[torch.Tensor, int, int, int, int]:
    """Pad (B, H, W, C) so H and W are multiples of window_size.
    Returns padded tensor and (Hp, Wp, pad_h, pad_w).
    """
    _, H, W, _ = x.shape
    pad_h = (window_size - H % window_size) % window_size
    pad_w = (window_size - W % window_size) % window_size
    if pad_h > 0 or pad_w > 0:
        # F.pad format: (left, right, top, bottom) on last two spatial dims
        x = x.permute(0, 3, 1, 2)          # (B, C, H, W)
        x = F.pad(x, (0, pad_w, 0, pad_h))
        x = x.permute(0, 2, 3, 1)          # (B, H+pad_h, W+pad_w, C)
    return x, H + pad_h, W + pad_w, pad_h, pad_w


def _compute_attn_mask(
    H: int, W: int, window_size: int, shift_size: int, device: torch.device
) -> Optional[torch.Tensor]:
    """Compute SW-MSA attention mask for (H, W) which must be multiples of window_size."""
    if shift_size == 0:
        return None
    img_mask = torch.zeros(1, H, W, 1, device=device)
    h_slices = (slice(0, -window_size), slice(-window_size, -shift_size), slice(-shift_size, None))
    w_slices = (slice(0, -window_size), slice(-window_size, -shift_size), slice(-shift_size, None))
    cnt = 0
    for hs in h_slices:
        for ws in w_slices:
            img_mask[:, hs, ws, :] = cnt
            cnt += 1
    mask_windows = _window_partition(img_mask, window_size).view(-1, window_size * window_size)
    attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
    return attn_mask.masked_fill(attn_mask != 0, -100.0).masked_fill(attn_mask == 0, 0.0)


# ---------------------------------------------------------------------------
# Window Multi-head Self-Attention
# ---------------------------------------------------------------------------

class WindowAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        window_size: tuple[int, int],
        num_heads: int,
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5

        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1), num_heads)
        )
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

        coords_h = torch.arange(window_size[0])
        coords_w = torch.arange(window_size[1])
        coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing="ij"))
        coords_flatten = torch.flatten(coords, 1)
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += window_size[0] - 1
        relative_coords[:, :, 1] += window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * window_size[1] - 1
        self.register_buffer("relative_position_index", relative_coords.sum(-1))

        self.qkv      = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj     = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.softmax  = nn.Softmax(dim=-1)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attn = (q * self.scale) @ k.transpose(-2, -1)

        index = self.relative_position_index.view(-1)  # type: ignore[union-attr]
        bias  = self.relative_position_bias_table[index].view(
            self.window_size[0] * self.window_size[1],
            self.window_size[0] * self.window_size[1], -1
        ).permute(2, 0, 1).contiguous().unsqueeze(0)
        attn = attn + bias

        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)

        attn = self.attn_drop(self.softmax(attn))
        return self.proj_drop(self.proj((attn @ v).transpose(1, 2).reshape(B_, N, C)))


# ---------------------------------------------------------------------------
# DropPath
# ---------------------------------------------------------------------------

class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.drop_prob == 0.0:
            return x
        keep = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        return x * torch.floor(torch.rand(shape, dtype=x.dtype, device=x.device) + keep) / keep


# ---------------------------------------------------------------------------
# Swin Transformer Block
# ---------------------------------------------------------------------------

class SwinTransformerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        window_size: int = 7,
        shift_size: int = 0,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float = 0.0,
        use_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        self.window_size = window_size
        self.shift_size  = shift_size
        self.use_checkpoint = use_checkpoint

        self.norm1 = nn.LayerNorm(dim)
        self.attn  = WindowAttention(
            dim=dim, window_size=_to_2tuple(window_size), num_heads=num_heads,
            qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop,
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = nn.LayerNorm(dim)
        mlp_hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden), nn.GELU(), nn.Dropout(drop),
            nn.Linear(mlp_hidden, dim), nn.Dropout(drop),
        )

    def _attn_forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, H, W, C) — may be any size; we pad to window_size multiple inside.
        Returns same shape as input.
        """
        B, H, W, C = x.shape

        # Pad to multiple of window_size
        x_pad, Hp, Wp, pad_h, pad_w = _pad_to_multiple(x, self.window_size)

        # Determine effective shift (no shift if feature map fits in one window)
        shift = self.shift_size if (Hp > self.window_size and Wp > self.window_size) else 0

        # Cyclic shift
        shifted = torch.roll(x_pad, shifts=(-shift, -shift), dims=(1, 2)) if shift > 0 else x_pad

        # Attention mask
        attn_mask = _compute_attn_mask(Hp, Wp, self.window_size, shift, x.device)

        # Window partition → attention → reverse
        windows   = _window_partition(shifted, self.window_size)
        windows   = windows.view(-1, self.window_size * self.window_size, C)
        attn_out  = self.attn(windows, mask=attn_mask)
        attn_out  = attn_out.view(-1, self.window_size, self.window_size, C)
        out       = _window_reverse(attn_out, self.window_size, Hp, Wp)

        # Reverse cyclic shift
        if shift > 0:
            out = torch.roll(out, shifts=(shift, shift), dims=(1, 2))

        # Crop padding
        out = out[:, :H, :W, :].contiguous()
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, H, W, C)"""
        shortcut = x
        x = self.norm1(x)

        if self.use_checkpoint:
            x = checkpoint.checkpoint(self._attn_forward, x, use_reentrant=False)
        else:
            x = self._attn_forward(x)

        x = shortcut + self.drop_path(x)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


# ---------------------------------------------------------------------------
# Patch Embedding
# ---------------------------------------------------------------------------

class PatchEmbed(nn.Module):
    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 4,
        in_chans: int = 1,
        embed_dim: int = 96,
        norm_layer: Optional[type[nn.Module]] = None,
    ) -> None:
        super().__init__()
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = norm_layer(embed_dim) if norm_layer else nn.Identity()

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        x = self.proj(x)                        # (B, C, H/P, W/P)
        B, C, H, W = x.shape
        x = self.norm(x.flatten(2).transpose(1, 2))  # (B, H*W, C)
        return x, H, W


# ---------------------------------------------------------------------------
# Patch Merging (Encoder downsampling ×2)
# ---------------------------------------------------------------------------

class PatchMerging(nn.Module):
    def __init__(self, dim: int, norm_layer: type[nn.Module] = nn.LayerNorm) -> None:
        super().__init__()
        self.norm      = norm_layer(4 * dim)
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)

    def forward(self, x: torch.Tensor, H: int, W: int) -> tuple[torch.Tensor, int, int]:
        """x: (B, H*W, C) → (B, (H/2)*(W/2), 2C)"""
        B, L, C = x.shape
        x = x.view(B, H, W, C)

        # Pad to even dims
        pad_h = H % 2
        pad_w = W % 2
        if pad_h or pad_w:
            x = x.permute(0, 3, 1, 2)
            x = F.pad(x, (0, pad_w, 0, pad_h))
            x = x.permute(0, 2, 3, 1)
            H, W = H + pad_h, W + pad_w

        x0 = x[:, 0::2, 0::2, :]
        x1 = x[:, 1::2, 0::2, :]
        x2 = x[:, 0::2, 1::2, :]
        x3 = x[:, 1::2, 1::2, :]
        x  = torch.cat([x0, x1, x2, x3], dim=-1).view(B, -1, 4 * C)
        return self.reduction(self.norm(x)), H // 2, W // 2


# ---------------------------------------------------------------------------
# Patch Expanding (Decoder upsampling ×2)
# ---------------------------------------------------------------------------

class PatchExpanding(nn.Module):
    def __init__(self, dim: int, norm_layer: type[nn.Module] = nn.LayerNorm) -> None:
        super().__init__()
        self.expand = nn.Linear(dim, 2 * dim, bias=False)
        self.norm   = norm_layer(dim // 2)

    def forward(self, x: torch.Tensor, H: int, W: int) -> tuple[torch.Tensor, int, int]:
        """x: (B, H*W, C) → (B, 2H*2W, C//2)"""
        B, L, C = x.shape
        x = self.expand(x).view(B, H, W, 2 * C)
        # Pixel shuffle: (B, H, W, 2C) → (B, 2H, 2W, C//2)
        x = x.view(B, H, W, 2, 2, C // 4).permute(0, 1, 3, 2, 4, 5).contiguous()
        x = x.view(B, 2 * H, 2 * W, C // 4)
        return self.norm(x.view(B, -1, C // 4)), H * 2, W * 2


class FinalPatchExpanding(nn.Module):
    """4× upsampling to restore original patch-grid resolution."""
    def __init__(self, dim: int, norm_layer: type[nn.Module] = nn.LayerNorm) -> None:
        super().__init__()
        self.expand = nn.Linear(dim, 16 * dim, bias=False)
        self.norm   = norm_layer(dim)

    def forward(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        B, L, C = x.shape
        x = self.expand(x).view(B, H, W, 16 * C)
        x = x.view(B, H, W, 4, 4, C).permute(0, 1, 3, 2, 4, 5).contiguous()
        x = x.view(B, 4 * H, 4 * W, C)
        x = self.norm(x)
        return x.permute(0, 3, 1, 2).contiguous()   # (B, C, 4H, 4W)


# ---------------------------------------------------------------------------
# Encoder Stage
# ---------------------------------------------------------------------------

class EncoderStage(nn.Module):
    def __init__(
        self,
        dim: int,
        depth: int,
        num_heads: int,
        window_size: int,
        mlp_ratio: float = 4.0,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float | list[float] = 0.0,
        downsample: bool = True,
        use_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        dpr = [drop_path] * depth if isinstance(drop_path, float) else drop_path
        self.blocks = nn.ModuleList([
            SwinTransformerBlock(
                dim=dim, num_heads=num_heads, window_size=window_size,
                shift_size=0 if i % 2 == 0 else window_size // 2,
                mlp_ratio=mlp_ratio, drop=drop, attn_drop=attn_drop,
                drop_path=dpr[i], use_checkpoint=use_checkpoint,
            )
            for i in range(depth)
        ])
        self._downsample = downsample
        self.downsample  = PatchMerging(dim) if downsample else None

    def forward(
        self, x: torch.Tensor, H: int, W: int
    ) -> tuple[torch.Tensor, int, int, torch.Tensor, int, int]:
        """
        Returns:
            x_down, Hd, Wd   — downsampled output (input to next stage)
            skip, H,  W      — skip connection at this stage's resolution
        """
        x = x.view(x.shape[0], H, W, x.shape[-1])
        for blk in self.blocks:
            x = blk(x)
        # skip: flatten back to sequence
        skip = x.reshape(x.shape[0], H * W, x.shape[-1])

        if self.downsample is not None:
            x_down, Hd, Wd = self.downsample(skip, H, W)
        else:
            x_down, Hd, Wd = skip, H, W

        return x_down, Hd, Wd, skip, H, W


# ---------------------------------------------------------------------------
# Decoder Stage
# Correct UNet order: upsample x → match skip spatial size → concat → process
# ---------------------------------------------------------------------------

class DecoderStage(nn.Module):
    def __init__(
        self,
        dim: int,            # dim of x coming IN (before upsample)
        skip_dim: int,       # dim of the skip connection
        out_dim: int,        # dim after concat_proj
        depth: int,
        num_heads: int,
        window_size: int,
        mlp_ratio: float = 4.0,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float | list[float] = 0.0,
        use_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        self.upsample   = PatchExpanding(dim)
        # After upsample dim becomes dim//2; concat with skip → dim//2 + skip_dim
        self.concat_proj = nn.Linear(dim // 2 + skip_dim, out_dim, bias=False)
        dpr = [drop_path] * depth if isinstance(drop_path, float) else drop_path
        self.blocks = nn.ModuleList([
            SwinTransformerBlock(
                dim=out_dim, num_heads=num_heads, window_size=window_size,
                shift_size=0 if i % 2 == 0 else window_size // 2,
                mlp_ratio=mlp_ratio, drop=drop, attn_drop=attn_drop,
                drop_path=dpr[i], use_checkpoint=use_checkpoint,
            )
            for i in range(depth)
        ])

    def forward(
        self,
        x: torch.Tensor, H: int, W: int,
        skip: torch.Tensor, sH: int, sW: int,
    ) -> tuple[torch.Tensor, int, int]:
        # 1. Upsample x: (B, H*W, dim) → (B, 2H*2W, dim//2)
        x, H, W = self.upsample(x, H, W)

        # 2. Align skip to (H, W) — handles any size mismatch from padding
        if sH != H or sW != W:
            B, _, C_s = skip.shape
            skip = skip.view(B, sH, sW, C_s).permute(0, 3, 1, 2)  # (B, C, sH, sW)
            skip = F.interpolate(skip, size=(H, W), mode="bilinear", align_corners=False)
            skip = skip.permute(0, 2, 3, 1).reshape(B, H * W, C_s)  # (B, H*W, C)

        # 3. Concat and project
        x = self.concat_proj(torch.cat([x, skip], dim=-1))

        # 4. Swin blocks
        x = x.view(x.shape[0], H, W, x.shape[-1])
        for blk in self.blocks:
            x = blk(x)
        x = x.reshape(x.shape[0], H * W, x.shape[-1])

        return x, H, W


# ---------------------------------------------------------------------------
# Swin-UNet
# ---------------------------------------------------------------------------

class SwinUNet(nn.Module):
    """
    Swin-UNet for multi-class medical image segmentation.

    Args:
        img_size:       Input image size (square). Default 224.
        in_chans:       Number of input channels. Default 1 (grayscale CT/MRI).
        num_classes:    Number of segmentation classes (including background).
        embed_dim:      Base embedding dimension. Default 96.
        depths:         Number of Swin blocks per encoder stage.
        num_heads:      Number of attention heads per stage.
        window_size:    Attention window size. Default 7.
        mlp_ratio:      MLP hidden dim ratio. Default 4.
        drop_rate:      Dropout rate.
        attn_drop_rate: Attention dropout rate.
        drop_path_rate: Stochastic depth rate.
        use_checkpoint: Enable gradient checkpointing to save GPU memory.
    """

    def __init__(
        self,
        img_size: int = 224,
        in_chans: int = 1,
        num_classes: int = 9,
        embed_dim: int = 96,
        depths: list[int] | None = None,
        num_heads: list[int] | None = None,
        window_size: int = 7,
        mlp_ratio: float = 4.0,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        drop_path_rate: float = 0.1,
        use_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        if depths is None:
            depths = [2, 2, 6, 2]
        if num_heads is None:
            num_heads = [3, 6, 12, 24]

        self.num_classes = num_classes
        self.num_stages  = len(depths)
        self.embed_dim   = embed_dim

        total_depth = sum(depths)
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, total_depth)]

        # Patch embedding
        self.patch_embed = PatchEmbed(
            img_size=img_size, patch_size=4, in_chans=in_chans,
            embed_dim=embed_dim, norm_layer=nn.LayerNorm,
        )
        self.pos_drop = nn.Dropout(drop_rate)

        # Encoder stages
        self.encoder_stages = nn.ModuleList()
        dpr_ptr = 0
        for i in range(self.num_stages):
            stage_dim = embed_dim * (2 ** i)
            self.encoder_stages.append(EncoderStage(
                dim=stage_dim, depth=depths[i], num_heads=num_heads[i],
                window_size=window_size, mlp_ratio=mlp_ratio,
                drop=drop_rate, attn_drop=attn_drop_rate,
                drop_path=dpr[dpr_ptr: dpr_ptr + depths[i]],
                downsample=(i < self.num_stages - 1),
                use_checkpoint=use_checkpoint,
            ))
            dpr_ptr += depths[i]

        # Bottleneck norm
        self.norm = nn.LayerNorm(embed_dim * (2 ** (self.num_stages - 1)))

        # Decoder stages — built to properly mirror encoder dims
        # Encoder dims (per stage): embed_dim * 2^i  for i in 0..num_stages-1
        # Decoder consumes skips from encoder stages in reverse order (skipping bottleneck)
        # Decoder stage j receives:
        #   x from stage above (dim = embed_dim * 2^(num_stages-1-j))
        #   skip from encoder stage (num_stages-2-j) (dim = embed_dim * 2^(num_stages-2-j))
        self.decoder_stages = nn.ModuleList()
        for j in range(self.num_stages - 1):
            enc_idx  = self.num_stages - 2 - j          # which encoder skip we consume
            x_dim    = embed_dim * (2 ** (self.num_stages - 1 - j))  # dim of incoming x
            skip_dim = embed_dim * (2 ** enc_idx)        # dim of skip
            out_dim  = embed_dim * (2 ** enc_idx)        # output dim (= skip dim)
            self.decoder_stages.append(DecoderStage(
                dim=x_dim, skip_dim=skip_dim, out_dim=out_dim,
                depth=depths[enc_idx], num_heads=num_heads[enc_idx],
                window_size=window_size, mlp_ratio=mlp_ratio,
                drop=drop_rate, attn_drop=attn_drop_rate,
                drop_path=0.0, use_checkpoint=use_checkpoint,
            ))

        # Final 4× upsample + segmentation head
        self.final_expand = FinalPatchExpanding(embed_dim, nn.LayerNorm)
        self.seg_head     = nn.Conv2d(embed_dim, num_classes, kernel_size=1)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Patch embedding: (B, C, H, W) → (B, H'*W', embed_dim)
        x, H, W = self.patch_embed(x)
        x = self.pos_drop(x)

        # Encoder — save skip at each stage's resolution
        skips: list[tuple[torch.Tensor, int, int]] = []
        for stage in self.encoder_stages:
            x, H, W, skip, sH, sW = stage(x, H, W)
            skips.append((skip, sH, sW))

        # Bottleneck norm (applied to the deepest stage output)
        x = self.norm(x)

        # Decoder — upsample then concat skip (skips[-1] is the bottleneck, skip it)
        for j, dec_stage in enumerate(self.decoder_stages):
            skip, sH, sW = skips[-(j + 2)]    # skip bottleneck, work outward
            x, H, W = dec_stage(x, H, W, skip, sH, sW)

        # Final 4× upsample to restore patch-grid resolution, then classify
        x = self.final_expand(x, H, W)         # (B, embed_dim, 4H, 4W)
        return self.seg_head(x)                 # (B, num_classes, H_orig, W_orig)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)