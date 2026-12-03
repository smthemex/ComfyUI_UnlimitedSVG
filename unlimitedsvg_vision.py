"""DeepEncoder (the Unlimited-SVG / DeepSeek-OCR vision tower) on comfy's ops layer.

Faithful port of D:/Downloads/Unlimited-SVG/deepencoder.py:

    image (2048^2)
      -> SAM ViT-B (ViTDet window attention + decomposed relative position)
         patch_embed 16x16 -> 12 blocks (window 14, global at 2/5/8/11)
         -> neck (1x1 conv, LayerNorm2d, 3x3 conv, LayerNorm2d) -> net_2 (stride2) -> net_3 (stride2)
      -> CLIP-L/14 ViT that *reuses* those SAM features as its patch embedding
         (24 blocks, 16 heads, quick_gelu, absolute pos-embed bicubically resized 16x16 -> 32x32)
      -> concat(CLIP[:, 1:], SAM.flatten) -> linear projector 2048 -> 1280

Two deliberate deviations, both numerically transparent:

* The 4 global attention blocks at 2048^2 have 16384 query rows. Upstream builds the
  full (1, 12, 16384, 16384) relative-position bias in one go (6.4 GB in bf16); here the
  query rows are processed in chunks so the bias stays ~100 MB. Row-wise softmax means
  chunking changes nothing but the summation order inside SDPA.
* Everything is built from `ops.Linear` / `ops.Conv2d` / `ops.LayerNorm`, so the tower
  rides on comfy's weight casting, quantized weights and model (un)loading.

Module names mirror the checkpoint exactly (`sam_model.blocks.0.attn.rel_pos_h`,
`vision_model.transformer.layers.3.mlp.fc1`, ...) so the plugin can load with strict=True.
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# rows of the relative-position bias computed at once; 256 keeps the (B, heads, rows, keys)
# float block around 100 MB for the 2048^2 case
ATTN_BIAS_CHUNK = 256


# --------------------------------------------------------------------------- #
# ViTDet helpers (verbatim maths from upstream)
# --------------------------------------------------------------------------- #
def window_partition(x: torch.Tensor, window_size: int) -> Tuple[torch.Tensor, Tuple[int, int]]:
    B, H, W, C = x.shape
    pad_h = (window_size - H % window_size) % window_size
    pad_w = (window_size - W % window_size) % window_size
    if pad_h > 0 or pad_w > 0:
        x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h))
    Hp, Wp = H + pad_h, W + pad_w
    x = x.view(B, Hp // window_size, window_size, Wp // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    return windows, (Hp, Wp)


def window_unpartition(windows: torch.Tensor, window_size: int, pad_hw: Tuple[int, int],
                       hw: Tuple[int, int]) -> torch.Tensor:
    Hp, Wp = pad_hw
    H, W = hw
    B = windows.shape[0] // (Hp * Wp // window_size // window_size)
    x = windows.view(B, Hp // window_size, Wp // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, Hp, Wp, -1)
    if Hp > H or Wp > W:
        x = x[:, :H, :W, :].contiguous()
    return x


def get_rel_pos(q_size: int, k_size: int, rel_pos: torch.Tensor) -> torch.Tensor:
    max_rel_dist = int(2 * max(q_size, k_size) - 1)
    if rel_pos.shape[0] != max_rel_dist:
        dtype = rel_pos.dtype
        rel_pos = rel_pos.to(torch.float32)
        rel_pos_resized = F.interpolate(
            rel_pos.reshape(1, rel_pos.shape[0], -1).permute(0, 2, 1),
            size=max_rel_dist,
            mode="linear",
        ).to(dtype)
        rel_pos_resized = rel_pos_resized.reshape(-1, max_rel_dist).permute(1, 0)
    else:
        rel_pos_resized = rel_pos

    q_coords = torch.arange(q_size, device=rel_pos.device)[:, None] * max(k_size / q_size, 1.0)
    k_coords = torch.arange(k_size, device=rel_pos.device)[None, :] * max(q_size / k_size, 1.0)
    relative_coords = (q_coords - k_coords) + (k_size - 1) * max(q_size / k_size, 1.0)
    return rel_pos_resized[relative_coords.long()]


def get_abs_pos_sam(abs_pos: torch.Tensor, tgt_size: int) -> torch.Tensor:
    dtype = abs_pos.dtype
    src_size = abs_pos.size(1)
    if src_size != tgt_size:
        old = abs_pos.permute(0, 3, 1, 2).to(torch.float32)
        new = F.interpolate(old, size=(tgt_size, tgt_size), mode="bicubic",
                            antialias=True, align_corners=False).to(dtype)
        return new.permute(0, 2, 3, 1)
    return abs_pos


def get_abs_pos_clip(abs_pos: torch.Tensor, tgt_size: int) -> torch.Tensor:
    """CLIP-L absolute position embedding: (1, 1+N, C) -> (1, 1+M, C), bicubic."""
    dim = abs_pos.size(-1)
    flat = abs_pos.squeeze(0)
    cls_token, old = flat[:1], flat[1:]
    src_size = int(math.sqrt(flat.shape[0] - 1))
    tgt = int(math.sqrt(tgt_size))
    dtype = abs_pos.dtype
    if src_size == tgt:
        return abs_pos
    old = old.view(1, src_size, src_size, dim).permute(0, 3, 1, 2).contiguous().to(torch.float32)
    new = F.interpolate(old, size=(tgt, tgt), mode="bicubic", antialias=True,
                        align_corners=False).to(dtype)
    new = new.permute(0, 2, 3, 1).view(tgt * tgt, dim)
    return torch.cat([cls_token, new], dim=0).view(1, tgt * tgt + 1, dim)


class LayerNorm2d(nn.Module):
    """LayerNorm2d from detectron2: (B, C, H, W) with per-channel affine."""

    def __init__(self, num_channels: int, eps: float = 1e-6, device=None, dtype=None):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels, device=device, dtype=dtype))
        self.bias = nn.Parameter(torch.zeros(num_channels, device=device, dtype=dtype))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        return self.weight[:, None, None] * x + self.bias[:, None, None]


# --------------------------------------------------------------------------- #
# SAM ViT-B
# --------------------------------------------------------------------------- #
class SamAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, input_size: Tuple[int, int],
                 use_rel_pos: bool, device=None, dtype=None, ops=None):
        super().__init__()
        ops = ops or nn
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.qkv = ops.Linear(dim, dim * 3, bias=True, device=device, dtype=dtype)
        self.proj = ops.Linear(dim, dim, bias=True, device=device, dtype=dtype)
        self.use_rel_pos = use_rel_pos
        if use_rel_pos:
            self.rel_pos_h = nn.Parameter(torch.zeros(2 * input_size[0] - 1, head_dim,
                                                      device=device, dtype=dtype))
            self.rel_pos_w = nn.Parameter(torch.zeros(2 * input_size[1] - 1, head_dim,
                                                      device=device, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, H, W = x.shape[0], x.shape[1], x.shape[2]
        n = H * W
        heads = self.num_heads
        qkv = self.qkv(x).reshape(B, n, 3, heads, -1).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # (B, heads, n, d)

        if not self.use_rel_pos:
            out = F.scaled_dot_product_attention(q, k, v)
        else:
            Rh = get_rel_pos(H, H, self.rel_pos_h)   # (H, H, d)
            Rw = get_rel_pos(W, W, self.rel_pos_w)   # (W, W, d)
            # decomposed relative position, computed once for every query row:
            # rel_h (B, heads, H*W, H) and rel_w (B, heads, H*W, W).  Only the outer
            # sum is chunked below, which is what explodes to (B, heads, N, N).
            rq = q.reshape(B, heads, H, W, -1)
            rel_h = torch.einsum("bmhwd,hkd->bmhwk", rq, Rh).reshape(B, heads, n, H)
            rel_w = torch.einsum("bmhwd,wkd->bmhwk", rq, Rw).reshape(B, heads, n, W)

            def bias_rows(start: int, stop: int) -> torch.Tensor:
                rh = rel_h[:, :, start:stop].unsqueeze(-1)      # (B, heads, rows, H, 1)
                rw = rel_w[:, :, start:stop].unsqueeze(-2)      # (B, heads, rows, 1, W)
                return (rh + rw).reshape(B, heads, stop - start, n)

            if n <= ATTN_BIAS_CHUNK:
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias_rows(0, n))
            else:
                parts = []
                for s in range(0, n, ATTN_BIAS_CHUNK):
                    e = min(s + ATTN_BIAS_CHUNK, n)
                    parts.append(F.scaled_dot_product_attention(
                        q[:, :, s:e], k, v, attn_mask=bias_rows(s, e)))
                out = torch.cat(parts, dim=2)
            del rel_h, rel_w

        out = out.permute(0, 2, 1, 3).reshape(B, H, W, -1)
        return self.proj(out)


class SamMLPBlock(nn.Module):
    def __init__(self, dim: int, mlp_dim: int, device=None, dtype=None, ops=None):
        super().__init__()
        ops = ops or nn
        self.lin1 = ops.Linear(dim, mlp_dim, device=device, dtype=dtype)
        self.lin2 = ops.Linear(mlp_dim, dim, device=device, dtype=dtype)

    def forward(self, x):
        return self.lin2(F.gelu(self.lin1(x)))


class SamBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float, input_size: Tuple[int, int],
                 window_size: int, eps: float, device=None, dtype=None, ops=None):
        super().__init__()
        ops = ops or nn
        self.norm1 = ops.LayerNorm(dim, eps=eps, device=device, dtype=dtype)
        self.attn = SamAttention(dim, num_heads,
                                 input_size if window_size == 0 else (window_size, window_size),
                                 use_rel_pos=True, device=device, dtype=dtype, ops=ops)
        self.norm2 = ops.LayerNorm(dim, eps=eps, device=device, dtype=dtype)
        self.mlp = SamMLPBlock(dim, int(dim * mlp_ratio), device=device, dtype=dtype, ops=ops)
        self.window_size = window_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x
        x = self.norm1(x)
        if self.window_size > 0:
            H, W = x.shape[1], x.shape[2]
            x, pad_hw = window_partition(x, self.window_size)
        x = self.attn(x)
        if self.window_size > 0:
            x = window_unpartition(x, self.window_size, pad_hw, (H, W))
        x = shortcut + x
        return x + self.mlp(self.norm2(x))


class SamPatchEmbed(nn.Module):
    def __init__(self, in_chans=3, embed_dim=768, kernel=16, stride=16, device=None, dtype=None, ops=None):
        super().__init__()
        ops = ops or nn
        self.proj = ops.Conv2d(in_chans, embed_dim, kernel_size=(kernel, kernel),
                               stride=(stride, stride), padding=(0, 0), device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).permute(0, 2, 3, 1)


class SamVisionEncoder(nn.Module):
    """ImageEncoderViT wrapper from deepencoder.build_sam_vit_b()."""

    def __init__(self, img_size=1024, patch_size=16, in_chans=3, embed_dim=768, depth=12,
                 num_heads=12, mlp_ratio=4.0, out_chans=256, window_size=14,
                 global_attn_indexes=(2, 5, 8, 11), norm_eps=1e-6,
                 device=None, dtype=None, ops=None):
        super().__init__()
        ops = ops or nn
        self.img_size = img_size
        self.patch_size = patch_size
        self.patch_embed = SamPatchEmbed(in_chans, embed_dim, patch_size, patch_size,
                                         device=device, dtype=dtype, ops=ops)
        self.pos_embed = nn.Parameter(torch.zeros(
            1, img_size // patch_size, img_size // patch_size, embed_dim, device=device, dtype=dtype))
        self.blocks = nn.ModuleList([
            SamBlock(embed_dim, num_heads, mlp_ratio,
                     input_size=(img_size // patch_size, img_size // patch_size),
                     window_size=0 if i in global_attn_indexes else window_size,
                     eps=norm_eps, device=device, dtype=dtype, ops=ops)
            for i in range(depth)
        ])
        self.neck = nn.Sequential(
            ops.Conv2d(embed_dim, out_chans, kernel_size=1, bias=False, device=device, dtype=dtype),
            LayerNorm2d(out_chans, device=device, dtype=dtype),
            ops.Conv2d(out_chans, out_chans, kernel_size=3, padding=1, bias=False, device=device, dtype=dtype),
            LayerNorm2d(out_chans, device=device, dtype=dtype),
        )
        self.net_2 = ops.Conv2d(256, 512, kernel_size=3, stride=2, padding=1, bias=False,
                                device=device, dtype=dtype)
        self.net_3 = ops.Conv2d(512, 1024, kernel_size=3, stride=2, padding=1, bias=False,
                                device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x)
        x = x + get_abs_pos_sam(self.pos_embed, x.size(1))
        for blk in self.blocks:
            x = blk(x)
        x = self.neck(x.permute(0, 3, 1, 2))
        x2 = self.net_2(x)
        return self.net_3(x2)


# --------------------------------------------------------------------------- #
# CLIP-L/14 text-free ViT (deepencoder.build_clip_l() == open_clip tower)
# --------------------------------------------------------------------------- #
def quick_gelu(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(1.702 * x)


class ClipEmbeddings(nn.Module):
    def __init__(self, hidden_size=1024, image_size=224, patch_size=14, num_channels=3,
                 device=None, dtype=None, ops=None):
        super().__init__()
        ops = ops or nn
        self.embed_dim = hidden_size
        self.image_size = image_size
        self.patch_size = patch_size
        self.class_embedding = nn.Parameter(torch.zeros(hidden_size, device=device, dtype=dtype))
        self.patch_embedding = ops.Conv2d(num_channels, hidden_size, kernel_size=patch_size,
                                          stride=patch_size, bias=False, device=device, dtype=dtype)
        self.num_patches = (image_size // patch_size) ** 2
        self.num_positions = self.num_patches + 1
        self.position_embedding = nn.Embedding(self.num_positions, hidden_size, device=device, dtype=dtype)
        self.register_buffer("position_ids", torch.arange(self.num_positions).expand((1, -1)),
                             persistent=False)

    def forward(self, pixel_values: torch.Tensor, patch_embeds: Optional[torch.Tensor]) -> torch.Tensor:
        if patch_embeds is None:
            patch_embeds = self.patch_embedding(pixel_values)
        patch_embeds = patch_embeds.flatten(2).transpose(1, 2)
        class_embeds = self.class_embedding.expand(patch_embeds.shape[0], 1, -1)
        embeddings = torch.cat([class_embeds, patch_embeds], dim=1)
        pos = self.position_embedding(self.position_ids)
        return embeddings + get_abs_pos_clip(pos, embeddings.size(1))


class ClipAttention(nn.Module):
    def __init__(self, hidden_size=1024, num_heads=16, device=None, dtype=None, ops=None):
        super().__init__()
        ops = ops or nn
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.qkv_proj = ops.Linear(hidden_size, hidden_size * 3, bias=True, device=device, dtype=dtype)
        self.out_proj = ops.Linear(hidden_size, hidden_size, bias=True, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        qkv = self.qkv_proj(x).view(bsz, seqlen, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(2)                       # (B, S, heads, d)
        q, k, v = (t.permute(0, 2, 1, 3) for t in (q, k, v))
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.permute(0, 2, 1, 3).reshape(bsz, seqlen, -1)
        return self.out_proj(out)


class ClipMLP(nn.Module):
    def __init__(self, dim=1024, hidden=4096, device=None, dtype=None, ops=None):
        super().__init__()
        ops = ops or nn
        self.fc1 = ops.Linear(dim, hidden, bias=True, device=device, dtype=dtype)
        self.fc2 = ops.Linear(hidden, dim, bias=True, device=device, dtype=dtype)

    def forward(self, x):
        return self.fc2(quick_gelu(self.fc1(x)))


class ClipBlock(nn.Module):
    def __init__(self, dim=1024, num_heads=16, ffn=4096, eps=1e-5, device=None, dtype=None, ops=None):
        super().__init__()
        ops = ops or nn
        self.self_attn = ClipAttention(dim, num_heads, device=device, dtype=dtype, ops=ops)
        self.mlp = ClipMLP(dim, ffn, device=device, dtype=dtype, ops=ops)
        self.layer_norm1 = ops.LayerNorm(dim, eps=eps, device=device, dtype=dtype)
        self.layer_norm2 = ops.LayerNorm(dim, eps=eps, device=device, dtype=dtype)

    def forward(self, x):
        h = x + self.self_attn(self.layer_norm1(x))
        return h + self.mlp(self.layer_norm2(h))


class ClipVisionTower(nn.Module):
    """CLIP-L/14 ViT that takes SAM's feature map as its patch embedding."""

    def __init__(self, hidden_size=1024, num_layers=24, num_heads=16, ffn=4096,
                 image_size=224, patch_size=14, eps=1e-5, device=None, dtype=None, ops=None):
        super().__init__()
        ops = ops or nn
        self.embeddings = ClipEmbeddings(hidden_size, image_size, patch_size,
                                        device=device, dtype=dtype, ops=ops)
        self.pre_layrnorm = ops.LayerNorm(hidden_size, eps=eps, device=device, dtype=dtype)
        self.transformer = nn.Module()
        self.transformer.layers = nn.ModuleList([
            ClipBlock(hidden_size, num_heads, ffn, eps, device=device, dtype=dtype, ops=ops)
            for _ in range(num_layers)
        ])

    def forward(self, pixel_values, patch_embeds):
        x = self.embeddings(pixel_values, patch_embeds)
        x = self.pre_layrnorm(x)
        for layer in self.transformer.layers:
            x = layer(x)
        return x


class LinearProjector(nn.Module):
    """deepencoder.MlpProjector(projector_type="linear"): one plain 2048 -> 1280 projection."""

    def __init__(self, input_dim=2048, n_embed=1280, device=None, dtype=None, ops=None):
        super().__init__()
        ops = ops or nn
        self.layers = ops.Linear(input_dim, n_embed, device=device, dtype=dtype)

    def forward(self, x):
        return self.layers(x)

# --------------------------------------------------------------------------- #
# device parking (partial load)
# --------------------------------------------------------------------------- #
def park_unmanaged(module, device) -> int:
    """Move the tensors comfy does *not* manage onto `device`; return how many moved.

    comfy's partial loader only relocates `comfy.ops` modules.  Everything else in this
    tower is a plain `nn.Parameter` / `nn.Embedding` / hand-written LayerNorm affine pair
    (`pos_embed`, `rel_pos_h/w`, `class_embedding`, CLIP's `position_embedding`, ...), so on
    a machine where the checkpoint does not fit and comfy reports

        loaded partially; ... MB loaded, ... MB offloaded

    those tensors stay on the CPU and the first forward dies with

        RuntimeError: Expected all tensors to be on the same device,
        but found at least two devices, cuda:0 and cpu!

    A full load hides the bug (`model.to(device)` moves everything), which is why it only
    shows up once VRAM is tight - e.g. after switching checkpoints with other models still
    resident.  The set is a few MB, so parking it is cheap; the comfy-managed weights are
    skipped so comfy's own accounting is untouched.
    """
    if device is None:
        return 0
    managed = set()
    for m in module.modules():
        if type(m).__module__.split(".")[0] == "comfy":
            for p in m.parameters(recurse=False):
                managed.add(id(p))
            for b in m.buffers(recurse=False):
                managed.add(id(b))
    moved = 0
    for p in module.parameters():
        if id(p) not in managed and p.device != device:
            p.data = p.data.to(device)
            moved += 1
    for b in module.buffers():
        if id(b) not in managed and isinstance(b, torch.Tensor) and b.device != device:
            b.data = b.data.to(device)
            moved += 1
    return moved
