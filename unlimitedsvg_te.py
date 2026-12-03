"""Unlimited-SVG on ComfyUI's own text-encoder core.

Upstream (baidu/Unlimited-SVG) is a DeepSeek-OCR style VLM:
  * DeepEncoder: SAM ViT-B -> CLIP-L/14, 2048^2 image -> 1024 patches (+32 newlines
    + 1 separator = 1057 vision tokens), 2048 -> 1280 linear projector
  * decoder: DeepSeek-V2 with `use_mla=False`, i.e. plain Llama MHA (10 heads x 128,
    RoPE theta 1e4) + DeepSeek MoE FFN (64 routed experts, top-6, 2 shared experts,
    layer 0 dense) + an untied lm_head, vocab 129280

Nothing here re-implements the transformer: the body is
`comfy.text_encoders.llama.Llama2_` (RMSNorm, q/k/v/o with comfy's fused
CombinedLinear, KV cache, attention dispatch via optimized_attention_for_device),
`comfy.text_encoders.llama.MLP` is reused verbatim for the dense layer and for every
expert, and the autoregressive loop drives `BaseGenerate.logits` / `sample_token` on top
of comfy's `init_kv_cache`.  Only the MoE router/expert dispatch and the vision tower
(the two things comfy has no equivalent for) are new code.

No ComfyUI source file is touched.
"""

import collections
import gc
import logging
import math
import traceback
import os
from dataclasses import dataclass
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

import comfy.model_management as mm
import comfy.model_patcher
import comfy.model_prefetch
import comfy.ops
import comfy.utils
import comfy_kitchen
from comfy.quant_ops import QuantizedTensor
from comfy.text_encoders import llama as cl
from comfy.text_encoders import token_stream as comfy_token_stream

# anti-degeneration guard thresholds (see UnlimitedSVGTE.generate docstring): healthy
# output peaks at 5 zero-ish tokens per 32-token window, the loop at 24-32
ZERO_BAN_AFTER = 12
ZERO_STOP_AFTER = 20
ZERO_WINDOW = 32

from . import unlimitedsvg_vision as vision
from .unlimitedsvg_cleanup import sanitize_svg_text


def _build_ngram_follows(history, n):
    """prefix tuple -> set of tokens that followed it (incremental, O(len(history)))."""
    follows = {}
    if not n or n < 2 or len(history) < n:
        return follows
    for i in range(len(history) - n + 1):
        follows.setdefault(tuple(history[i:i + n - 1]), set()).add(history[i + n - 1])
    return follows

# --------------------------------------------------------------------------- #
# constants taken from the upstream inference script
# --------------------------------------------------------------------------- #
IMAGE_TOKEN_ID = 128815      # '<image>'
BOS_ID = 0
EOS_ID = 1
PROMPT_SUFFIX = " SVG:"
VISION_TOKENS_PER_SIDE = 32   # ceil((2048 // 16) / 4)
IMAGE_SIZE = 2048
VOCAB_SIZE = 129280

TOKENIZER_META_KEY = "unlimitedsvg_tokenizer_json"
KV_PREALLOC = 4096           # tokens of KV cache reserved up front (grows on demand above it)
GRAPH_MAX_SLOTS = 20480      # above this the pinned FixedKV cache is not worth its VRAM
_GRAPH_FAILED = False        # once a capture fails, never retry in this process
_GRAPH_KEEPALIVE = []        # holds the aborted attempt's tensors so the allocator frees nothing
LOG = logging.getLogger("UnlimitedSVG")


# --------------------------------------------------------------------------- #
# config / modules
# --------------------------------------------------------------------------- #
@dataclass
class UnlimitedSVGConfig(cl.Llama2Config):
    vocab_size: int = VOCAB_SIZE
    hidden_size: int = 1280
    intermediate_size: int = 6848
    num_hidden_layers: int = 12
    num_attention_heads: int = 10
    num_key_value_heads: int = 10
    max_position_embeddings: int = 32768
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    head_dim: int = 128
    qkv_bias: bool = False
    final_norm: bool = True
    lm_head: bool = False            # created by the TE class (see logits())
    mlp_activation: str = "silu"
    stop_tokens: tuple = (EOS_ID,)
    # DeepSeek-V2 MoE
    n_routed_experts: int = 64
    n_shared_experts: int = 2
    moe_intermediate_size: int = 896
    first_k_dense_replace: int = 1
    num_experts_per_tok: int = 6
    norm_topk_prob: bool = False
    routed_scaling_factor: float = 1.0
    # checkpoint packaging: experts stored as two fused [E, 2I, H] / [E, H, I] banks
    fused_experts: bool = False
    # ... and those banks are int8 (weights only, per-row scale) instead of bf16
    int8_experts: bool = False


class Int8ExpertBank(nn.Module):
    """int8 expert bank: [E, out, in] int8 weights + [E, out, 1] per-row scales.

    comfy's `ops.MoEExperts` can hold an int8 bank too, but its per-expert accessor rebuilds a
    QuantizedTensor and calls a generic dequantize - measured at 2.6 ms/layer here, versus
    0.6 ms for gather + one multiply + cast. On a decoder that generates one token at a time
    that difference is the whole point of the int8 build, so the bank is stored plainly.

    State-dict names are unchanged (`gate_up.weight` / `gate_up.weight_scale`), so the
    converter output is the same layout as the bf16 build - only the dtype differs.
    """

    def __init__(self, num_experts: int, in_features: int, out_features: int,
                 compute_dtype=torch.bfloat16, device=None):
        super().__init__()
        self.num_experts = num_experts
        self.in_features = in_features
        self.out_features = out_features
        self.compute_dtype = compute_dtype
        self.weight = nn.Parameter(
            torch.zeros(num_experts, out_features, in_features, dtype=torch.int8, device=device),
            requires_grad=False)
        self.weight_scale = nn.Parameter(
            torch.zeros(num_experts, out_features, 1, dtype=torch.float32, device=device),
            requires_grad=False)

    def _park(self, device):
        # plain nn.Parameters are invisible to comfy's partial loader, so an int8 checkpoint
        # that did not fit would leave both banks on the CPU and fail with a device mismatch
        if self.weight.device != device:
            self.weight.data = self.weight.data.to(device)
        if self.weight_scale.device != device:
            self.weight_scale.data = self.weight_scale.data.to(device)

    def gather(self, idx: torch.Tensor) -> torch.Tensor:
        """Experts `idx` as one dequantized [k, out, in] tensor (one multiply for the whole k)."""
        self._park(idx.device)
        w = self.weight.index_select(0, idx).to(self.compute_dtype)
        s = self.weight_scale.index_select(0, idx).to(self.compute_dtype)
        return w * s

    def expert(self, i: int, like: torch.Tensor = None) -> torch.Tensor:
        if like is not None:
            self._park(like.device)
        return self.weight[i].to(self.compute_dtype) * self.weight_scale[i].to(self.compute_dtype)


class DeepseekMoE(nn.Module):
    """DeepseekV2MoE (inference path only).

    Two storage layouts, chosen by whatever the checkpoint carries:

    * **per-expert** (`experts.<i>.{gate,up,down}_proj.weight`): names match the upstream
      checkpoint 1:1, each expert is a `comfy.text_encoders.llama.MLP`, and dispatch walks the
      experts that actually received tokens.
    * **fused** (`gate_up.weight` [E, 2I, H] + `down.weight` [E, H, I]): comfy's native
      `ops.MoEExperts` bank. A single-token decode step gathers the top-k experts and runs one
      batched GEMM pair instead of 3 kernels x k experts, which is where the launch-bound decode
      spends its time; longer sequences use comfy's `moe_experts_forward` grouped dispatch.
    """

    def __init__(self, config: UnlimitedSVGConfig, device=None, dtype=None, ops=None,
                 fused: bool = False, int8: bool = False):
        super().__init__()
        ops = ops or nn
        self.top_k = config.num_experts_per_tok
        self.num_experts = config.n_routed_experts
        self.routed_scaling_factor = config.routed_scaling_factor
        self.norm_topk_prob = config.norm_topk_prob
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.moe_intermediate_size
        self.fused = bool(fused) and (int8 or hasattr(ops, "MoEExperts"))
        if fused and not self.fused:
            LOG.warning("[UnlimitedSVG] fused expert banks requested but this ops class has no "
                        "MoEExperts; falling back to per-expert linears")

        # router: fp32 GEMM, exactly like upstream MoEGate (see gate_logits())
        self.gate = ops.Linear(config.hidden_size, config.n_routed_experts, bias=False,
                               device=device, dtype=dtype)
        if self.fused:
            if int8:
                # weights-only int8: plain containers, so a decode step is gather + one
                # multiply (see Int8ExpertBank) instead of comfy's generic per-expert dequant
                self.gate_up = Int8ExpertBank(config.n_routed_experts, config.hidden_size,
                                              config.moe_intermediate_size * 2,
                                              compute_dtype=dtype or torch.bfloat16, device=device)
                self.down = Int8ExpertBank(config.n_routed_experts, config.moe_intermediate_size,
                                           config.hidden_size,
                                           compute_dtype=dtype or torch.bfloat16, device=device)
            else:
                self.gate_up = ops.MoEExperts(config.n_routed_experts, config.hidden_size,
                                              config.moe_intermediate_size * 2, bias=False,
                                              device=device, dtype=dtype)
                self.down = ops.MoEExperts(config.n_routed_experts, config.moe_intermediate_size,
                                           config.hidden_size, bias=False,
                                           device=device, dtype=dtype)
        else:
            self.experts = nn.ModuleList([
                cl.MLP(config, device=device, dtype=dtype, ops=ops,
                       intermediate_size=config.moe_intermediate_size)
                for _ in range(config.n_routed_experts)
            ])
        self.shared_experts = cl.MLP(
            config, device=device, dtype=dtype, ops=ops,
            intermediate_size=config.moe_intermediate_size * config.n_shared_experts)

    def gate_logits(self, flat: torch.Tensor) -> torch.Tensor:
        weight = self.gate.weight
        if isinstance(weight, torch.Tensor) and weight.dtype in (torch.bfloat16, torch.float16):
            # upstream runs the router in float32; keep it there so top-k routing is bit-stable
            try:
                with comfy.ops.CastBiasWeightContext(self.gate, flat, offloadable=True) as (w, _b):
                    return F.linear(flat.float(), w.float(), None)
            except Exception:
                pass
        return self.gate(flat).float()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        shape = x.shape
        flat = x.reshape(-1, shape[-1])

        logits = self.gate_logits(flat)
        scores = logits.softmax(dim=-1, dtype=torch.float32)
        topk_weight, topk_idx = torch.topk(scores, k=self.top_k, dim=-1, sorted=False)
        if self.top_k > 1 and self.norm_topk_prob:
            topk_weight = topk_weight / (topk_weight.sum(dim=-1, keepdim=True) + 1e-20)
        topk_weight = topk_weight * self.routed_scaling_factor

        if self.fused:
            out = self._fused_dispatch(flat, topk_idx, topk_weight)
        else:
            out = self._dispatch(flat, topk_idx, topk_weight)
        return out.view(*shape).to(x.dtype) + self.shared_experts(identity)

    # -- fused bank ------------------------------------------------------- #
    @staticmethod
    def _fused_gate(x: torch.Tensor) -> torch.Tensor:
        """[E, 2I] bank holds cat([gate_proj, up_proj]) -> SwiGLU on the fused output."""
        gate, up = x.chunk(2, dim=-1)
        return F.silu(gate) * up

    def _fused_dispatch(self, flat, topk_idx, topk_weight):
        w_gu, w_dn = self.gate_up.weight, self.down.weight
        int8 = isinstance(self.gate_up, Int8ExpertBank)
        if flat.shape[0] == 1 and int8:
            # decode, int8 banks: gather the k experts (one multiply for all of them), then the
            # same two batched GEMMs as the bf16 path - 0.6 ms/layer vs 2.6 ms through comfy's
            # per-expert dequantize
            k = topk_idx.shape[1]
            idx = topk_idx[0]
            gu = self.gate_up.gather(idx)                              # (k, 2I, H)
            dn = self.down.gather(idx)                                 # (k, H, I)
            xk = flat.unsqueeze(0).expand(k, -1, -1)
            h = torch.bmm(xk, gu.transpose(1, 2))
            gate, up = h.chunk(2, dim=-1)
            y = torch.bmm(F.silu(gate) * up, dn.transpose(1, 2))
            return (y.squeeze(1).float() * topk_weight[0].unsqueeze(-1)).sum(dim=0, keepdim=True)

        # NOTE: comfy's QuantizedTensor subclasses torch.Tensor, so test for it first -
        # `isinstance(w, torch.Tensor)` is True for both a bf16 bank and an int8 one.
        quantized = isinstance(w_gu, QuantizedTensor)
        if flat.shape[0] == 1 and not quantized:
            # decode: one token, so every chosen expert gets exactly one row. Gather the k
            # banks and run two batched GEMMs - no per-expert loop, no host sync at all.
            k = topk_idx.shape[1]
            idx = topk_idx[0]                                          # (k,)
            gu = w_gu.index_select(0, idx)                             # (k, 2I, H)
            dn = w_dn.index_select(0, idx)                             # (k, H, I)
            xk = flat.unsqueeze(0).expand(k, -1, -1)                   # (k, 1, H)
            h = torch.bmm(xk, gu.transpose(1, 2))                      # (k, 1, 2I)
            gate, up = h.chunk(2, dim=-1)
            y = torch.bmm(F.silu(gate) * up, dn.transpose(1, 2))       # (k, 1, H)
            return (y.squeeze(1).float() * topk_weight[0].unsqueeze(-1)).sum(dim=0, keepdim=True)

        if flat.shape[0] == 1:
            # same fast path for an int8 bank: pull the k selected experts out as
            # QuantizedTensor views, dequantize those rows only (k * 2I * H elements instead of
            # the whole bank) and run the same two batched GEMMs in bf16.
            k = topk_idx.shape[1]
            idx = topk_idx[0].tolist()
            gu = torch.stack([self.gate_up.expert_weight(i).dequantize().to(flat.dtype) for i in idx])
            dn = torch.stack([self.down.expert_weight(i).dequantize().to(flat.dtype) for i in idx])
            xk = flat.unsqueeze(0).expand(k, -1, -1)
            h = torch.bmm(xk, gu.transpose(1, 2))
            gate, up = h.chunk(2, dim=-1)
            y = torch.bmm(F.silu(gate) * up, dn.transpose(1, 2))
            return (y.squeeze(1).float() * topk_weight[0].unsqueeze(-1)).sum(dim=0, keepdim=True)

        # prefill / batched: group by expert over the fused bank. `bank_resident` casts the
        # bank once instead of once per expert, and the weighting stays in fp32 like upstream
        # (comfy's own moe_experts_forward multiplies per expert in the compute dtype, which
        # costs a bit of agreement with the reference).
        num_tokens, top_k = topk_idx.shape
        order = torch.argsort(topk_idx.reshape(-1))
        counts = torch.bincount(topk_idx.reshape(-1), minlength=self.num_experts).tolist()
        sorted_tokens = flat[(order // top_k)]
        sorted_out = torch.empty_like(sorted_tokens)
        start = 0
        if int8:
            # prompt pass: dequantize only the experts that actually received tokens
            for expert_idx, n in enumerate(counts):
                if n == 0:
                    continue
                chunk = sorted_tokens[start:start + n]
                gate, up = F.linear(chunk, self.gate_up.expert(expert_idx, like=chunk)).chunk(2, dim=-1)
                sorted_out[start:start + n] = F.linear(F.silu(gate) * up,
                                                        self.down.expert(expert_idx, like=chunk))
                start += n
            resorted = torch.empty_like(sorted_out)
            resorted[order] = sorted_out
            return (resorted.view(num_tokens, top_k, -1).float()
                    * topk_weight.unsqueeze(-1)).sum(dim=1)
        with self.gate_up.bank_resident(flat) as gu, self.down.bank_resident(flat) as dn:
            for expert_idx, n in enumerate(counts):
                if n == 0:
                    continue
                chunk = sorted_tokens[start:start + n]
                gate, up = gu.expert_linear(chunk, expert_idx).chunk(2, dim=-1)
                sorted_out[start:start + n] = dn.expert_linear(F.silu(gate) * up, expert_idx)
                start += n
        resorted = torch.empty_like(sorted_out)
        resorted[order] = sorted_out
        return (resorted.view(num_tokens, top_k, -1).float()
                * topk_weight.unsqueeze(-1)).sum(dim=1)

    # -- per-expert ------------------------------------------------------- #
    def _dispatch(self, flat, topk_idx, topk_weight):
        """Group the (token, slot) assignments by expert, then one weighted sum.

        Same shape of work as upstream `moe_infer`: expert outputs stay in the compute dtype
        (`new_x[idxs] = outs`), the weighted reduction happens once in fp32 at the end.  Doing
        the multiply per expert instead would add a cast + a multiply per expert (72 extra
        kernels per token at top_k=6) for no fidelity gain.
        """
        num_tokens, top_k = topk_idx.shape
        order = torch.argsort(topk_idx.reshape(-1))
        counts = torch.bincount(topk_idx.reshape(-1), minlength=self.num_experts).tolist()
        sorted_tokens = flat[(order // top_k)]
        sorted_out = torch.empty_like(sorted_tokens)

        start = 0
        for expert_idx, n in enumerate(counts):
            if n == 0:
                continue
            sorted_out[start:start + n] = self.experts[expert_idx](sorted_tokens[start:start + n])
            start += n

        resorted = torch.empty_like(sorted_out)
        resorted[order] = sorted_out
        return (resorted.view(num_tokens, top_k, -1).float()
                * topk_weight.unsqueeze(-1)).sum(dim=1)


class UnlimitedSVGBody(cl.Llama2_):
    """Llama2_ plus the DeepSeek MoE layers and the DeepEncoder vision tower."""

    def __init__(self, config: UnlimitedSVGConfig, device=None, dtype=None, ops=None):
        super().__init__(config, device=device, dtype=dtype, ops=ops)
        ops = ops or nn
        # swap the dense FFN for the MoE on every layer past first_k_dense_replace
        for i, layer in enumerate(self.layers):
            if i >= config.first_k_dense_replace:
                layer.mlp = DeepseekMoE(config, device=device, dtype=dtype, ops=ops,
                                        fused=getattr(config, "fused_experts", False),
                                        int8=getattr(config, "int8_experts", False))

        self.sam_model = vision.SamVisionEncoder(device=device, dtype=dtype, ops=ops)
        self.vision_model = vision.ClipVisionTower(device=device, dtype=dtype, ops=ops)
        self.projector = vision.LinearProjector(2048, config.hidden_size,
                                                device=device, dtype=dtype, ops=ops)
        embed_std = 1 / math.sqrt(config.hidden_size)
        self.image_newline = nn.Parameter(torch.randn(config.hidden_size, device=device, dtype=dtype) * embed_std)
        self.view_seperator = nn.Parameter(torch.randn(config.hidden_size, device=device, dtype=dtype) * embed_std)

    # -- vision ---------------------------------------------------------- #
    def encode_image(self, image: torch.Tensor, device, dtype) -> torch.Tensor:
        """(1,3,2048,2048) in [0,1] -> (1057, 1280) vision tokens for the LLM.

        Runs under `torch.autocast` like the upstream script does, which keeps LayerNorm /
        softmax in fp32 while the GEMMs stay bf16 - that is the reference numerics and it is
        visible in the output (plain bf16 layernorm alone costs ~4% relative error here).
        """
        x = image.to(device=device, dtype=dtype)
        # comfy's partial loader only moves `comfy.ops` modules; the tower's plain Parameters
        # (pos_embed, rel_pos_h/w, class_embedding, CLIP's position_embedding) would stay on the
        # CPU and blow up in `x + get_abs_pos_sam(...)` the moment the checkpoint does not fit
        moved = (vision.park_unmanaged(self.sam_model, device)
                 + vision.park_unmanaged(self.vision_model, device)
                 + vision.park_unmanaged(self.projector, device))
        if moved:
            LOG.info(f"[UnlimitedSVG] parked {moved} non-comfy vision tensors on {device} "
                     "(partial load leaves plain Parameters on the CPU)")
        use_autocast = device.type == "cuda" and dtype in (torch.bfloat16, torch.float16)
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=use_autocast):
            sam = self.sam_model(x)                               # (1, 1024, 32, 32)
            clip = self.vision_model(x, sam)                      # (1, 1025, 1024)
            feat = torch.cat((clip[:, 1:], sam.flatten(2).permute(0, 2, 1)), dim=-1)
            feat = self.projector(feat)                           # (1, 1024, 1280)

        side = int(round(math.sqrt(feat.shape[1])))
        grid = feat.view(side, side, -1)
        newline = self.image_newline.to(device=feat.device, dtype=feat.dtype)
        sep = self.view_seperator.to(device=feat.device, dtype=feat.dtype)
        grid = torch.cat([grid, newline[None, None, :].expand(side, 1, grid.shape[-1])], dim=1)
        return torch.cat([grid.reshape(-1, grid.shape[-1]), sep[None, :]], dim=0)


class UnlimitedSVGTE(cl.BaseLlama, cl.BaseGenerate, torch.nn.Module):
    def __init__(self, config_dict=None, dtype=None, device=None, operations=None):
        super().__init__()
        cfg = dict(config_dict or {})
        config = UnlimitedSVGConfig(**cfg)
        self.config = config
        self.num_layers = config.num_hidden_layers

        operations = operations or comfy.ops.manual_cast
        self.model = UnlimitedSVGBody(config, device=device, dtype=dtype, ops=operations)
        self.lm_head = operations.Linear(config.hidden_size, config.vocab_size, bias=False,
                                         device=device, dtype=dtype)
        self.dtype = dtype

    # -- generation ------------------------------------------------------- #
    def logits(self, x):
        """Same contract as BaseGenerate.logits, but the untied head lives on the TE."""
        head = x[:, -1:]
        module = self.lm_head
        if not module.comfy_cast_weights:
            return torch.nn.functional.linear(head, module.weight.to(x), None)
        with comfy.ops.CastBiasWeightContext(module, head, offloadable=True) as (weight, _bias):
            return torch.nn.functional.linear(head, weight, None)

    def _graph_decode_ready(self, device, batch: int, capacity: int) -> bool:
        """Flash-decode + FixedKV is what makes a capture safe: its position/seqlen live on the
        device, so nothing inside the step touches host state.

        A capture also pins the whole KV cache up front (FixedKV cannot grow or the graph would
        write into a stale buffer), so skip it when the card cannot afford that.
        """
        if batch != 1 or device.type != "cuda":
            return False
        flash = getattr(comfy_kitchen, "flash_attention_decode_is_available", None)
        if flash is None or not flash(device):
            return False
        if bool(getattr(mm.args, "disable_cuda_graphs", False)):
            return False
        if capacity > GRAPH_MAX_SLOTS:
            LOG.info(f"[UnlimitedSVG] max_tokens needs {capacity} KV slots (> {GRAPH_MAX_SLOTS}); "
                     "using the eager decode loop")
            return False
        kv_bytes = 2 * self.num_layers * capacity * self.config.num_key_value_heads \
            * self.config.head_dim * 2                       # bf16 K and V
        if mm.get_free_memory(device) < kv_bytes + (1 << 30):
            LOG.info(f"[UnlimitedSVG] not enough free VRAM for a {kv_bytes / 1e9:.2f} GB pinned KV "
                     "cache; using the eager decode loop (fast_decode skipped)")
            return False
        return True

    def _capture_decode_graph(self, embeds, max_length, device, dtype):
        """Prefill, then capture ONE decode step (embed -> blocks -> norm -> head) in a graph.

        The step is driven layer by layer instead of through `Llama2_.forward`, because that
        wrapper runs comfy's prefetch queue, and a prefetch inside a capture is fatal: it copies
        weights CPU->GPU, which CUDA forbids while capturing ("Cannot copy between CPU and CUDA
        tensors during CUDA graph capture"). Driving the blocks keeps the step purely device-side
        work, which is also what makes replay reproduce the eager result exactly.

        Every piece is static here: the token id, the position tensor (RoPE is computed from it on
        the device), and comfy's FixedKV cache, whose position/seqlen are device tensors.
        """
        global _GRAPH_FAILED, _GRAPH_KEEPALIVE
        if _GRAPH_FAILED:
            LOG.info("[UnlimitedSVG] fast_decode skipped: an earlier capture attempt failed in "
                     "this process")
            return None
        model = self.model
        prompt_len = embeds.shape[1]
        capacity = prompt_len + max_length
        # Only the fused export can be captured reliably: the per-expert build runs 192 small
        # Linears per layer, and their cast/offload cycle re-fetches weights from the host inside
        # the step (fatal in a capture). It is also ~4x slower eagerly, so the advice is the same
        # either way: use the -fused checkpoint.
        moe = model.layers[self.config.first_k_dense_replace].mlp
        if not getattr(moe, "fused", False):
            LOG.info("[UnlimitedSVG] fast_decode skipped: this checkpoint stores 192 per-expert "
                     "linears (per-expert dispatch). Convert with the plugin's converter (fused "
                     "banks are the default) to enable the CUDA-graph decode path")
            return None
        off = [n for n, p in self.named_parameters() if p.device.type != device.type]
        if off:
            LOG.info(f"[UnlimitedSVG] fast_decode skipped: {len(off)} weights are still on CPU "
                     f"(e.g. {off[0]}); comfy is streaming them, and a capture cannot fetch them")
            return None

        was_fixed = getattr(model, "fixed_kv", False)
        model.fixed_kv = True
        cache = model.init_kv_cache(1, capacity, device, dtype)
        graph = None
        cast_flags = []
        try:
            static_tok = torch.zeros((1, 1), dtype=torch.long, device=device)
            static_pos = torch.zeros((1, 1), dtype=torch.long, device=device)
            oa = cl.optimized_attention_for_device(device, mask=False, small_input=True)
            layers = list(model.layers)

            def body():
                cache[0].prepare(1)                    # position <- seqlen, seqlen += 1 (shared)
                x = model.embed_tokens(static_tok, out_dtype=dtype)
                freqs = model.compute_freqs_cis(static_pos, device)
                for i, layer in enumerate(layers):
                    x, _ = layer(x, attention_mask=None, freqs_cis=freqs,
                                 optimized_attention=oa, past_key_value=cache[i])
                if model.norm is not None:
                    x = model.norm(x)
                return self.logits(x)[:, -1]

            with torch.inference_mode():
                x, _, _ = model.forward(None, embeds=embeds, attention_mask=None,
                                        past_key_values=cache)
                prefill_logits = self.logits(x)[:, -1]
                static_tok[0, 0] = int(prefill_logits.argmax(-1))
                static_pos[0, 0] = prompt_len

                # comfy's Linear forwards through CastBiasWeightContext(offloadable=True) and
                # afterwards async-offloads the weight back to the CPU; under memory pressure the
                # next use re-fetches it, and an H2D copy inside a capture is fatal. The weights
                # are already bf16 on the device, so the cast is a no-op: turn it off for the
                # captured step (checked per call in Linear.forward), restoring it afterwards.
                for m in self.modules():
                    if hasattr(m, "comfy_cast_weights") and m.comfy_cast_weights:
                        cast_flags.append((m, True))
                        m.comfy_cast_weights = False
                for _ in range(3):
                    body()
            torch.cuda.synchronize()

            graph = torch.cuda.CUDAGraph()
            with torch.inference_mode(), torch.cuda.graph(graph):
                static_logits = body()
            torch.cuda.synchronize()
            # warmup + capture each advanced the shared counters and wrote into the first decode
            # slots; rewind so the first replay writes where the prompt ends
            for kv in cache:
                kv.seqlen.fill_(prompt_len)
                kv.index = prompt_len
        except Exception as e:
            for m, prev in cast_flags:
                m.comfy_cast_weights = prev
            # A failed capture can leave the async allocator with blocks that were allocated
            # inside the graph and are freed outside it, which aborts the process. So: never try
            # again in this process, and keep everything alive so nothing gets freed.
            _GRAPH_FAILED = True
            model.fixed_kv = was_fixed
            _GRAPH_KEEPALIVE.extend([cache, graph, locals().get("static_tok"),
                                     locals().get("static_pos")])
            # a failed capture leaves allocations in the graph pool; if the cyclic GC later
            # collects anything holding them, cudaMallocAsync aborts the process. Freeze instead.
            gc.freeze()
            LOG.warning(f"[UnlimitedSVG] CUDA graph capture failed ({type(e).__name__}: {e}); "
                        "falling back to the eager decode loop for the rest of this session "
                        "(no retry, to keep the CUDA allocator consistent)")
            LOG.debug("[UnlimitedSVG] capture traceback://n%s", traceback.format_exc())
            return None
        for m, prev in cast_flags:
            m.comfy_cast_weights = prev
        LOG.info(f"[UnlimitedSVG] captured decode step into a CUDA graph "
                 f"(capacity {capacity} tokens, +{(2 * len(cache) * capacity * 10 * 128 * 2) / 1e9:.2f} GB KV)")
        return {"graph": graph, "tok": static_tok, "pos": static_pos,
                "logits": static_logits, "cache": cache, "prompt_len": prompt_len,
                "prefill_logits": prefill_logits, "was_fixed": was_fixed}

    def _head_all(self, x):
        """lm_head over every position of x ([1, L, H]) -> [1, L, vocab]."""
        module = self.lm_head
        if not module.comfy_cast_weights:
            return torch.nn.functional.linear(x, module.weight.to(x), None)
        with comfy.ops.CastBiasWeightContext(module, x, offloadable=True) as (weight, _bias):
            return torch.nn.functional.linear(x, weight, None)

    def _verify_step(self, ids_t, cache, pos_start):
        """Forward L>1 tokens against an existing cache and return per-position logits.

        `Llama2_.forward` builds its causal mask as (past+seq)², which only lines up when the
        whole context is fed at once (prefill). For verification we need q=L against K=past+L, so
        the blocks are driven directly with an [1,1,L,past+L] mask - comfy's Attention still does
        the qkv/rope/cache work, and its tuple cache already writes several positions at `index`.
        """
        model = self.model
        L = ids_t.shape[1]
        dtype = self.dtype or torch.bfloat16
        x = model.embed_tokens(ids_t, out_dtype=dtype)
        mask = None
        if L > 1:
            mask = torch.zeros((1, 1, L, pos_start + L), dtype=x.dtype, device=x.device)
            for j in range(L):
                if pos_start + j + 1 < pos_start + L:
                    mask[0, 0, j, pos_start + j + 1:] = torch.finfo(x.dtype).min / 4
        freqs = model.compute_freqs_cis(
            torch.arange(pos_start, pos_start + L, device=x.device).unsqueeze(0), x.device)
        oa = cl.optimized_attention_for_device(x.device, mask=mask is not None, small_input=True)
        new_cache = []
        for i, layer in enumerate(model.layers):
            x, kv = layer(x, attention_mask=mask, freqs_cis=freqs,
                          optimized_attention=oa, past_key_value=cache[i])
            new_cache.append(kv)
        if model.norm is not None:
            x = model.norm(x)
        return self._head_all(x), new_cache

    def _spec_generate(self, embeds, max_length, draft_len, repetition_penalty, presence_penalty,
                       no_repeat_ngram_size, stop_tokens, execution_dtype, prompt_ids,
                       zero_guard_ids, stats):
        """n-gram speculative decoding (greedy): draft K tokens, verify K+1 in one forward.

        The draft is "the last 3-gram of what we wrote also occurred earlier - take what followed
        it there". No draft model, no extra state, and it fits how this model writes SVG:
        repetitive path/coordinate patterns are highly predictable from the recent context.
        Verification is one forward over [pending, d1..dK], so a step costs one forward (barely
        more than a single-token one on a launch-bound decoder) and commits up to K+1 tokens.

        The plain tuple cache is what makes this possible: it writes several positions at `index`
        and can be rolled back by rewriting the index (stale slots get overwritten next step).
        """
        device = embeds.device
        prompt = list(prompt_ids) if prompt_ids is not None else []
        n_prompt = embeds.shape[1]
        stop_tokens = set(int(t) for t in (stop_tokens or []))
        if zero_guard_ids:
            zero_guard_ids = set(int(t) for t in zero_guard_ids)
        penalize = cl.penalty_active(repetition_penalty, presence_penalty)

        # index of every 3-gram seen so far -> the position right after it
        ngram_pos = {}
        indexed = 0

        def index_stream(stream):
            """Record 3-gram -> the position of the token that FOLLOWED it (needs a successor)."""
            nonlocal indexed
            n = len(stream)
            while indexed + 4 <= n:
                ngram_pos.setdefault(tuple(stream[indexed:indexed + 3]), []).append(indexed + 3)
                indexed += 1

        zero_tensor = (torch.tensor(sorted(zero_guard_ids), device=device, dtype=torch.long)
                       if zero_guard_ids else None)

        def apply_bans(logits_1d, ctx):
            """logits_1d: [vocab] view -> returns a [1, vocab] tensor with bans applied."""
            lg = logits_1d.unsqueeze(0)
            if penalize and ctx:
                mask = torch.zeros((lg.shape[-1],), dtype=torch.bool, device=device)
                mask.index_fill_(0, torch.tensor(ctx, device=device, dtype=torch.long), True)
                lg = torch.where(mask.unsqueeze(0),
                                 cl.apply_penalty(lg, repetition_penalty, presence_penalty), lg)
            if no_repeat_ngram_size and no_repeat_ngram_size >= 2 \
                    and len(ctx) >= no_repeat_ngram_size:
                banned = ngram_pos.get(tuple(ctx[-(no_repeat_ngram_size - 1):]))
                if banned:
                    lg = lg.clone()
                    lg[:, torch.tensor(sorted(banned), device=device, dtype=torch.long)] = \
                        torch.finfo(lg.dtype).min
            if zero_guard_ids and len(ctx) >= ZERO_BAN_AFTER \
                    and all(t in zero_guard_ids for t in ctx[-ZERO_BAN_AFTER:]):
                lg = lg.clone()
                lg[:, zero_tensor] = torch.finfo(lg.dtype).min
            return lg

        cache = self.init_kv_cache(embeds.shape[0], n_prompt + min(max_length, KV_PREALLOC),
                                   device, execution_dtype)
        generated = []
        accepted_total = steps_total = 0
        pbar = comfy.utils.ProgressBar(max_length)

        try:
            with torch.inference_mode():
                x, _, cache = self.model.forward(None, embeds=embeds, attention_mask=None,
                                                 past_key_values=cache)
                pending = int(apply_bans(self.logits(x)[:, -1][0],
                                         prompt).argmax(-1)[0])
            pbar.update(1)
            generated.append(pending)

            while len(generated) < max_length:
                if pending in stop_tokens:
                    break
                stream = prompt + generated
                index_stream(stream)

                drafts = []
                cand = ngram_pos.get(tuple(stream[-3:])) if len(stream) >= 3 else None
                if cand:
                    first = cand[-1]                     # most recent earlier occurrence
                    drafts = [t for t in stream[first:first + draft_len] if t not in stop_tokens]
                    drafts = drafts[:draft_len]

                seq = [pending] + drafts                 # what we feed and verify
                ids_t = torch.tensor([seq], device=device, dtype=torch.long)
                pos_start = cache[0][2]                  # committed length == next slot
                with torch.inference_mode():
                    all_logits, cache = self._verify_step(ids_t, cache, pos_start)
                    all_logits = all_logits[0]           # [L, vocab]

                # logits[j] predicts the token after seq[j]; context of j is base + seq[:j+1]
                base = prompt + generated[:-1]
                picks = torch.cat([apply_bans(all_logits[j], base + seq[:j + 1])
                                   for j in range(len(seq))], dim=0).argmax(-1).tolist()

                matched = 0
                for j, d in enumerate(drafts):
                    if picks[j] != d:
                        break
                    matched += 1
                accepted_total += matched
                steps_total += 1

                keep = 1 + matched                       # pending + accepted drafts stay in KV
                dropped = len(seq) - keep
                if dropped:
                    for li in range(len(cache)):
                        k, v, idx = cache[li]
                        cache[li] = (k, v, idx - dropped)

                if stats is not None:
                    stats["spec_accepted"] = accepted_total
                    stats["spec_steps"] = steps_total

                for i in range(1, matched + 1):
                    generated.append(seq[i])
                pending = picks[matched]
                generated.append(pending) if len(generated) < max_length else None
                pbar.update(max(1, min(max_length - len(generated) + 1, 1 + matched)))

                if zero_guard_ids and len(generated) >= ZERO_STOP_AFTER:
                    if all(t in zero_guard_ids for t in generated[-ZERO_STOP_AFTER:]):
                        LOG.warning("[UnlimitedSVG] degenerate zero-coordinate loop persisted "
                                    f"past {ZERO_STOP_AFTER} consecutive tokens - stopping early")
                        if stats is not None:
                            stats["degenerate_stop"] = True
                        break
        finally:
            comfy.model_prefetch.cleanup_prefetch_queues()

        if stats is not None:
            stats["spec_accepted"] = accepted_total
            stats["spec_steps"] = steps_total
            stats.setdefault("guard_bans", 0)
        LOG.info(f"[UnlimitedSVG] speculative decode: {accepted_total} drafted tokens accepted "
                 f"over {steps_total} verify steps "
                 f"({accepted_total / max(steps_total, 1):.2f} per step, "
                 f"{len(generated)} tokens total)")
        return generated[:max_length]

    def _rescue(self, generated, prompt_embeds, tokenizer, remaining, device, dtype,
                max_prefix):
        """Sanitise the text written so far and re-prefill it in one forward.

        Returns `{ids, logits, cache, stats, prefix}` or None when the cleanup found nothing
        to fix (the common case - then this costs one decode + one regex pass, no forward).
        """
        text = tokenizer.decode(generated)
        cleaned, cs = sanitize_svg_text(text)
        if not cs.changed or not cleaned.strip():
            return None
        if cs.kept == 0:
            # nothing complete survived (the loop ate the very first element): continuing from
            # an almost-empty prefix reproduces the same attractor, so start the drawing over
            # from the prompt with the new seed - that is "try again", not "continue"
            ids = []
            cs.reason = (cs.reason + ", " if cs.reason else "") + "restarted from prompt"
        else:
            ids = tokenizer.encode(cleaned)
        # a rescue must stay bounded: trim whole elements off the tail until the prefix fits
        for _ in range(8):
            if not ids or len(ids) <= max_prefix or not cleaned:
                break
            target = int(len(cleaned) * (max_prefix / max(len(ids), 1)))
            cut = cleaned.rfind("/>", 0, target)
            if cut < 0:
                break
            cleaned = cleaned[:cut + 2]
            ids = tokenizer.encode(cleaned)
            cs.reason = (cs.reason + ", " if cs.reason else "") + "trimmed for prefill"
        if ids and len(ids) < 4:
            return None
        if ids:
            emb = self.model.embed_tokens(torch.tensor([ids], device=device, dtype=torch.long),
                                          out_dtype=dtype)
            new_embeds = torch.cat([prompt_embeds.to(dtype), emb], dim=1)
        else:
            new_embeds = prompt_embeds.to(dtype)
        # the re-prefill must build a PLAIN tuple cache: if the model is still in fixed_kv mode
        # (set by the graph capture) init_kv_cache would hand back a FixedKV, which the eager
        # decode loop then misreads
        was_fixed = getattr(self.model, "fixed_kv", False)
        self.model.fixed_kv = False
        try:
            cache = self.init_kv_cache(1, new_embeds.shape[1] + max(8, remaining),
                                       device, dtype)
            x, _, cache = self.model.forward(None, embeds=new_embeds.clone(),
                                             attention_mask=None, past_key_values=cache)
            logits = self.logits(x)[:, -1]
        finally:
            self.model.fixed_kv = was_fixed
        return {"ids": ids, "logits": logits, "cache": cache,
                "stats": cs, "prefix": new_embeds.shape[1], "restart": not ids}

    def generate(self, embeds, do_sample=False, max_length=8192, temperature=0.0, top_k=0,
                 top_p=1.0, min_p=0.0, repetition_penalty=1.0, no_repeat_ngram_size=0,
                 seed=0, stop_tokens=None, execution_dtype=None, prompt_ids=None,
                 presence_penalty=0.0, zero_guard_ids=None, stats=None, graph=False,
                 spec_draft=0, tokenizer=None, cleanup_every=0, auto_rescue=False,
                 rescue_temp=0.5, max_prefix=8192):
        """Greedy / sampled decode on comfy's KV cache.

        Mirrors `BaseGenerate.generate`, plus HF's `no_repeat_ngram_size` (the official
        eval script passes 35).  `BaseGenerate` cannot express it because it only keeps a
        seen-token mask, so the loop is reimplemented here from the same building blocks
        (`init_kv_cache`, `logits`, `sample_token`, ProgressBar).

        `spec_draft` (K > 0) switches to n-gram speculative decoding: draft K tokens by
        replaying the most recent occurrence of the last 3-gram, verify them all in ONE forward
        of K+1 tokens (the plain tuple cache supports multi-token writes at `index` and rolls
        back by rewriting the index), keep the longest matching prefix. Greedy only. On this
        launch-bound decoder a 5-token forward costs barely more than a 1-token one, so the win
        is roughly `accepted_tokens` per forward.

        `zero_guard_ids` enables the anti-degeneration guard. On long, complex illustrations
        this decoder sometimes falls into a zero-coordinate loop - it emits the token "0"
        (with its separator) 20-30 times in a row inside a path's `d` attribute, which no_repeat_ngram_size=35
        cannot catch because a different non-zero token breaks the n-gram every ~25 tokens.
        Everything drawn after the loop starts is corrupt (observed: perfectly drawn eye
        groups that never appear because the face paths around them collapsed to zeros).
        Healthy output never has more than 5 zero-ish tokens in any 32-token window, while
        the loop shows 24-32, so: after 12 consecutive zero-ish tokens ban those ids for one
        step (the model resumes with a real coordinate); if 20 still come out, stop early.

        `auto_rescue` (needs `tokenizer`) is the maintainer's remedy for that loop: every
        `cleanup_every` tokens - and immediately when the zero density crosses 24/32 - the
        text written so far is sanitised (`unlimitedsvg_cleanup.sanitize_svg_text`: cut the
        collapsed tail of a path, drop repeated trajectories and zero-area elements), the
        cleaned prefix is re-prefilled in ONE forward and decoding continues from it with a
        fresh seed and sampling enabled.  This is what turns "the face is missing" into a
        usable drawing: in a real dump the corrupt paths were giant filled blobs painted
        over a face the model had already drawn correctly.
        """
        device = embeds.device
        if stop_tokens is None:
            stop_tokens = list(self.config.stop_tokens)
        stop_tokens = set(int(t) for t in stop_tokens)

        if execution_dtype is None:
            execution_dtype = cl.generate_dtype(device)
        embeds = embeds.to(execution_dtype)
        if embeds.ndim == 2:
            embeds = embeds.unsqueeze(0)

        # Pristine copy of the prompt embeddings: comfy's text stack writes into the tensor it
        # is handed (the prefill below mutates `embeds` in place), and the rescue needs the
        # original prompt to re-prefill from. Must be taken BEFORE any forward runs.
        rescue_on = bool(auto_rescue) and tokenizer is not None
        prompt_embeds = embeds.clone() if rescue_on else None

        max_cache_len = embeds.shape[1] + max_length
        if spec_draft and auto_rescue:
            # the draft/verify loop is greedy-only and keeps its own cache/index bookkeeping,
            # so a mid-run re-prefill would desync it; rescue wins (it is the one that fixes
            # output), the speculative path is an optional, measured-negative experiment
            spec_draft = 0
        if spec_draft and not do_sample:
            # the n-gram draft/verify loop needs the plain tuple cache (it writes several
            # positions at `index` and rolls back by rewriting the index) and does not
            # compose with the captured single-token graph
            return self._spec_generate(
                embeds, max_length=max_length, draft_len=int(spec_draft),
                repetition_penalty=repetition_penalty, presence_penalty=presence_penalty,
                no_repeat_ngram_size=no_repeat_ngram_size, stop_tokens=stop_tokens,
                execution_dtype=execution_dtype, prompt_ids=prompt_ids,
                zero_guard_ids=zero_guard_ids, stats=stats)
        use_graph = bool(graph) and self._graph_decode_ready(
            device, embeds.shape[0], embeds.shape[1] + max_length)
        gstate = None
        cache_capacity = max_cache_len if use_graph else embeds.shape[1] + min(max_length, KV_PREALLOC)
        if use_graph:
            gstate = self._capture_decode_graph(embeds, max_length, device, execution_dtype)
            use_graph = gstate is not None
            if gstate is not None:
                past_key_values = gstate["cache"]
            else:
                cache_capacity = embeds.shape[1] + min(max_length, KV_PREALLOC)
        if gstate is None:
            past_key_values = self.init_kv_cache(embeds.shape[0], cache_capacity, device, execution_dtype)
        if max_cache_len > cache_capacity:
            LOG.info(f"[UnlimitedSVG] kv cache preallocated for {cache_capacity} tokens "
                     f"(budget {max_cache_len}); it grows on demand past that")
        generator = torch.Generator(device=device).manual_seed(seed) if do_sample else None

        # ---- rescue state (text-level repair of a degenerate run, see docstring) ----
        rescue_count = 0
        restarts = 0
        carry_logits = None                  # logits produced by a rescue re-prefill
        forced_rescue = None                 # degenerate tail hit: repair instead of stopping
        next_cleanup = int(cleanup_every) if (rescue_on and cleanup_every) else None
        zero_window = collections.deque(maxlen=ZERO_WINDOW) if zero_guard_ids else None

        history = list(prompt_ids) if prompt_ids is not None else []
        ngram_follows = {}
        ngram_n = max(2, int(no_repeat_ngram_size or 0))   # HF treats n<2 as "no-op except unigrams"
        seen_all = set(history) if no_repeat_ngram_size == 1 else None
        if no_repeat_ngram_size and no_repeat_ngram_size >= 2:
            ngram_follows = _build_ngram_follows(history, ngram_n)

        generated = []
        decode_tokens = torch.empty((embeds.shape[0], 1), dtype=torch.long, device=device)
        penalize = cl.penalty_active(repetition_penalty, presence_penalty)
        penalty_mask = None
        pbar = comfy.utils.ProgressBar(max_length)

        zero_guard_tensor = None
        guard_bans = 0
        if zero_guard_ids:
            zero_guard_ids = set(int(t) for t in zero_guard_ids)
            zero_guard_tensor = torch.tensor(sorted(zero_guard_ids), device=device, dtype=torch.long)
        if stats is not None:
            stats.update({"guard_bans": 0, "first_ban": None, "degenerate_stop": False,
                          "rescues": 0})

        try:
            pending_logits = gstate["prefill_logits"] if gstate is not None else None
            for step_idx in range(max_length):
                # ---- rescue: text-level repair of a degenerate run, then new seed --------
                if rescue_on and generated:
                    reason = None
                    if forced_rescue is not None:
                        reason, forced_rescue = forced_rescue, None
                    elif next_cleanup is not None and len(generated) >= next_cleanup:
                        reason = f"scheduled ({cleanup_every} tokens)"
                    elif (zero_window is not None and len(zero_window) >= ZERO_WINDOW
                          and sum(1 for t in zero_window if t in zero_guard_ids) >= 24):
                        reason = "zero-density 24/32"
                    if reason is not None:
                        if next_cleanup is not None:
                            next_cleanup = len(generated) + cleanup_every
                        state = self._rescue(generated, prompt_embeds, tokenizer,
                                             max_length - len(generated), device,
                                             execution_dtype, max_prefix)
                        if state is not None and state.get("restart"):
                            # a pathological image can loop again right after a restart; each one
                            # costs a prompt prefill, so cap them and then just keep drawing
                            restarts += 1
                            if restarts > 3:
                                LOG.warning("[UnlimitedSVG] 3 restarts did not escape the loop; "
                                            "carrying on without further rescues")
                                rescue_on = False
                                state = None
                        if state is not None:
                            if gstate is not None:
                                # a rebuilt cache cannot be replayed by the captured graph
                                _GRAPH_KEEPALIVE.append(gstate)
                                self.model.fixed_kv = gstate["was_fixed"]
                                gstate = None
                                pending_logits = None
                                # graph mode never refreshed `embeds`; the eager loop needs the
                                # last token, not the 1060-token prompt, or the mask explodes
                                embeds = self.model.embed_tokens(
                                    torch.tensor([[generated[-1]]], device=device,
                                                 dtype=torch.long), out_dtype=execution_dtype)
                            generated = list(state["ids"])
                            history = list(prompt_ids or []) + generated
                            if seen_all is not None:
                                seen_all = set(history)
                            if no_repeat_ngram_size and no_repeat_ngram_size >= 2:
                                ngram_follows = _build_ngram_follows(history, ngram_n)
                            penalty_mask = None
                            past_key_values = state["cache"]
                            carry_logits = state["logits"]
                            if not do_sample:
                                do_sample = True
                                temperature = rescue_temp
                                LOG.info("[UnlimitedSVG] rescue switched this run to sampling "
                                         f"(t={rescue_temp}) - greedy would repeat the loop")
                            rescue_count += 1
                            generator = torch.Generator(device=device).manual_seed(
                                seed + 7919 * rescue_count)
                            if zero_window is not None:
                                zero_window.clear()
                            if stats is not None:
                                stats["rescues"] = rescue_count
                            LOG.info(
                                f"[UnlimitedSVG] rescue #{rescue_count} at {len(history)} ctx "
                                f"({reason}): {state['stats'].summary()}; re-prefilled "
                                f"{state['prefix']} tokens, continuing with seed "
                                f"{seed + 7919 * rescue_count}")
                            continue

                if carry_logits is not None:
                    logits = carry_logits
                    carry_logits = None
                elif gstate is not None:
                    if pending_logits is not None:
                        logits = pending_logits
                        pending_logits = None
                    else:
                        gstate["pos"][0, 0] = gstate["prompt_len"] + step_idx - 1   # slot written == position
                        gstate["graph"].replay()
                        logits = gstate["logits"]
                else:
                    x, _, past_key_values = self.model.forward(
                        None, embeds=embeds, attention_mask=None, past_key_values=past_key_values)
                    logits = self.logits(x)[:, -1]

                if penalize:
                    if penalty_mask is None:
                        penalty_mask = torch.zeros((logits.shape[-1],), dtype=torch.bool, device=device)
                        if history:
                            penalty_mask.index_fill_(0, torch.tensor(history, device=device, dtype=torch.long), True)
                    logits = torch.where(penalty_mask.unsqueeze(0),
                                         cl.apply_penalty(logits, repetition_penalty, presence_penalty),
                                         logits)

                if seen_all is not None:
                    if seen_all:
                        logits[:, torch.tensor(sorted(seen_all), device=device, dtype=torch.long)] = \
                            torch.finfo(logits.dtype).min
                elif ngram_follows and len(history) >= ngram_n - 1:
                    banned = ngram_follows.get(tuple(history[-(ngram_n - 1):]))
                    if banned:
                        logits[:, torch.tensor(sorted(banned), device=device, dtype=torch.long)] = \
                            torch.finfo(logits.dtype).min

                # anti-degeneration guard: break "0 0 0 ..." coordinate loops (see docstring)
                zero_banned = False
                if zero_guard_ids and len(generated) >= ZERO_BAN_AFTER:
                    tail = generated[-ZERO_BAN_AFTER:]
                    if all(t in zero_guard_ids for t in tail):
                        logits[:, zero_guard_tensor] = torch.finfo(logits.dtype).min
                        zero_banned = True
                        guard_bans += 1
                        if stats is not None and stats["first_ban"] is None:
                            stats["first_ban"] = len(generated)

                next_token = self.sample_token(logits, temperature, top_k, top_p, min_p,
                                               repetition_penalty, [], generator,
                                               do_sample=do_sample, presence_penalty=0.0)
                decode_tokens.copy_(next_token)
                if penalty_mask is not None:
                    penalty_mask.index_fill_(0, decode_tokens[0], True)

                token_id = int(decode_tokens[0].item())
                generated.append(token_id)
                if zero_window is not None:
                    zero_window.append(token_id)
                history.append(token_id)
                if seen_all is not None:
                    seen_all.add(token_id)
                elif no_repeat_ngram_size and len(history) >= ngram_n:
                    prefix = tuple(history[-ngram_n:-1])
                    ngram_follows.setdefault(prefix, set()).add(history[-1])
                comfy_token_stream.report_generated_tokens(generated)
                pbar.update(1)

                if zero_guard_ids and len(generated) >= ZERO_STOP_AFTER:
                    tail = generated[-ZERO_STOP_AFTER:]
                    if all(t in zero_guard_ids for t in tail):
                        if stats is not None:
                            stats["degenerate_stop"] = True
                        if rescue_on:
                            # do not give up: repair the text and keep drawing
                            forced_rescue = f"{ZERO_STOP_AFTER} consecutive zeros"
                        else:
                            LOG.warning("[UnlimitedSVG] degenerate zero-coordinate loop persisted "
                                        f"past {ZERO_STOP_AFTER} consecutive tokens despite the "
                                        "guard - stopping early")
                            break

                if token_id in stop_tokens:
                    break

                if gstate is not None:
                    # the replay feeds a token id; embedding happens inside the captured graph
                    gstate["tok"][0, 0] = token_id
                else:
                    embeds = self.model.embed_tokens(decode_tokens, out_dtype=execution_dtype)
                del logits, next_token
        finally:
            comfy.model_prefetch.cleanup_prefetch_queues()
            if gstate is not None:
                self.model.fixed_kv = gstate["was_fixed"]

        if stats is not None:
            stats["guard_bans"] = guard_bans
        return generated


# --------------------------------------------------------------------------- #
# tokenizer
# --------------------------------------------------------------------------- #
class UnlimitedSVGTokenizer:
    """Thin wrapper over the checkpoint's HF `tokenizer.json` (byte-level BPE).

    `tokenizers` is already a hard dependency of ComfyUI (comfy/sd1_clip.py imports it),
    so this stays byte-exact with the upstream `AutoTokenizer` without pulling in
    transformers: verified identical ids for the prompt suffix and identical text for
    decoded token streams.
    """

    def __init__(self, tokenizer_json: str):
        from tokenizers import Tokenizer
        self._tok = Tokenizer.from_str(tokenizer_json)

    def encode(self, text: str) -> List[int]:
        return self._tok.encode(text, add_special_tokens=False).ids

    def decode(self, ids) -> str:
        return self._tok.decode([int(i) for i in ids], skip_special_tokens=False)


TOKENIZER_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tokenizer")


def _tokenizer_from_meta(metadata, tokenizer_path=None, ckpt_path=None) -> UnlimitedSVGTokenizer:
    """Resolve the tokenizer, preferring whatever the checkpoint carries itself.

    Order: embedded metadata -> explicit path -> files next to the checkpoint ->
    the copy shipped inside this plugin.  The bundled copy is the safety net that makes
    the plugin work with a checkpoint converted by someone else's tooling, so no
    sidecar file ever has to sit in models/text_encoders.
    """
    raw = metadata.get(TOKENIZER_META_KEY) if metadata else None
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", errors="ignore")
    if isinstance(raw, str) and raw.lstrip().startswith("{"):
        try:
            tok = UnlimitedSVGTokenizer(raw)
            LOG.info("[UnlimitedSVG] tokenizer from checkpoint metadata (embedded)")
            return tok
        except Exception as e:
            LOG.warning(f"[UnlimitedSVG] embedded tokenizer unreadable ({e}); trying files")

    candidates = []
    if tokenizer_path:
        candidates.append(tokenizer_path)
    if ckpt_path:
        base = os.path.splitext(ckpt_path)[0]
        candidates += [base + ".tokenizer.json", os.path.join(os.path.dirname(ckpt_path), "tokenizer.json")]
    for path in candidates:
        if path and os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                tok = UnlimitedSVGTokenizer(f.read())
            LOG.info(f"[UnlimitedSVG] tokenizer from {path}")
            return tok

    bundled = os.path.join(TOKENIZER_DIR, "tokenizer.json")
    if os.path.exists(bundled):
        with open(bundled, "r", encoding="utf-8") as f:
            tok = UnlimitedSVGTokenizer(f.read())
        LOG.info(f"[UnlimitedSVG] tokenizer from the plugin's bundled copy ({bundled}); "
                 "the checkpoint carries no tokenizer of its own")
        return tok

    raise ValueError(
        "UnlimitedSVG: no tokenizer found. Either re-export the checkpoint with "
        "tools/convert_unlimitedsvg.py (it embeds tokenizer.json into the safetensors "
        f"metadata) or restore {bundled} from the plugin repository.")


# --------------------------------------------------------------------------- #
# loading
# --------------------------------------------------------------------------- #
class UnlimitedSVGModelWrapper:
    """What the loader node hands to the sampler node."""

    def __init__(self, te: UnlimitedSVGTE, patcher: comfy.model_patcher.ModelPatcher,
                 tokenizer: UnlimitedSVGTokenizer, quantized: bool, missing: List[str],
                 unexpected: List[str], fused: bool = False):
        self.te = te
        self.patcher = patcher
        self.tokenizer = tokenizer
        self.quantized = quantized
        self.missing = missing
        self.unexpected = unexpected
        self.fused = fused

    @property
    def device(self):
        return mm.text_encoder_device()

    def execution_dtype(self) -> torch.dtype:
        if mm.should_use_bf16(self.device):
            return torch.bfloat16
        return torch.float32


def _is_unlimitedsvg(state_dict) -> bool:
    return ("model.sam_model.patch_embed.proj.weight" in state_dict
            and "model.vision_model.pre_layrnorm.weight" in state_dict
            and "model.embed_tokens.weight" in state_dict)


def load_unlimitedsvg(checkpoint_path: str, dtype_name: str = "auto") -> UnlimitedSVGModelWrapper:
    LOG.info(f"[UnlimitedSVG] loading {checkpoint_path}")
    state_dict, metadata = comfy.utils.load_torch_file(checkpoint_path, safe_load=True, return_metadata=True)
    if metadata is None:
        metadata = {}

    if not _is_unlimitedsvg(state_dict):
        raise ValueError(
            f"{os.path.basename(checkpoint_path)} is not an Unlimited-SVG checkpoint "
            "(missing model.sam_model / model.vision_model / model.embed_tokens keys)")

    quantized = comfy.utils.detect_layer_quantization(state_dict, "") is not None
    fused = any(k.endswith(".mlp.gate_up.weight") for k in state_dict)
    # int8 expert banks: same fused layout, int8 weights + per-row scale sidecar
    bank_key = next((k for k in state_dict if k.endswith(".mlp.gate_up.weight")), None)
    int8_banks = bool(fused and bank_key is not None and state_dict[bank_key].dtype == torch.int8)
    if not fused and not any(k.endswith(".mlp.experts.0.gate_proj.weight") for k in state_dict):
        raise ValueError(
            f"{os.path.basename(checkpoint_path)}: no MoE expert weights found "
            "(expected either experts.<i>.gate_proj.* or the fused gate_up/down banks)")

    dtype = torch.bfloat16
    if dtype_name == "fp16" or (dtype_name == "auto" and not mm.should_use_bf16(mm.text_encoder_device())):
        dtype = torch.float16 if dtype_name == "fp16" else torch.float32

    tokenizer = _tokenizer_from_meta(metadata, ckpt_path=checkpoint_path)

    load_device = mm.text_encoder_device()
    offload_device = mm.text_encoder_offload_device()
    if (quantized or fused) and not int8_banks:
        # same op set comfy hands a quantized diffusion model: MixedPrecisionOps.Linear reads
        # the .comfy_quant / weight_scale sidecar keys and keeps the bank quantized.  It is also
        # the only ops set that provides MoEExperts, i.e. the fused [E, out, in] expert bank.
        operations = comfy.ops.mixed_precision_ops(
            {"mixed_ops": True}, dtype,
            disabled=comfy.ops.get_disabled_quant_formats(load_device))
    else:
        # int8 banks are plain containers (they dequantize themselves), so the rest of the
        # network is ordinary bf16 and manual_cast is the right (and cheapest) op set
        operations = comfy.ops.manual_cast

    te = UnlimitedSVGTE({"fused_experts": fused, "int8_experts": int8_banks},
                        dtype=dtype, device="cpu", operations=operations)
    # no assign=True here: quantized layers replace module.weight inside their own
    # _load_from_state_dict hook, and assign= would trip over the int8 tensors
    result = te.load_state_dict(state_dict, strict=False)
    missing = list(result.missing_keys)
    unexpected = list(result.unexpected_keys)
    if missing or unexpected:
        raise ValueError(
            "UnlimitedSVG: checkpoint does not match the module layout "
            f"({len(missing)} missing, {len(unexpected)} unexpected). First missing: "
            f"{missing[:6]} first unexpected: {unexpected[:6]}")
    te.requires_grad_(False)
    te.eval()
    del state_dict

    load_device = mm.text_encoder_device()
    offload_device = mm.text_encoder_offload_device()
    patcher = comfy.model_patcher.ModelPatcher(te, load_device=load_device, offload_device=offload_device)
    LOG.info(f"[UnlimitedSVG] loaded on comfy TE core (quantized={quantized}, fused_experts={fused}, "
             f"int8_banks={int8_banks}, dtype={dtype}, load_device={load_device}, "
             f"offload={offload_device})")
    return UnlimitedSVGModelWrapper(te, patcher, tokenizer, quantized, [], [], fused=fused)


# --------------------------------------------------------------------------- #
# prompt / image plumbing
# --------------------------------------------------------------------------- #
def build_input_ids(tokenizer: UnlimitedSVGTokenizer, suffix: str = PROMPT_SUFFIX) -> List[int]:
    """[BOS] + 1057 <image> ids (32x32 grid + 32 newlines + separator) + '<suffix>'."""
    n = VISION_TOKENS_PER_SIDE
    ids = [BOS_ID]
    ids += [IMAGE_TOKEN_ID] * ((n + 1) * n + 1)     # ([t]*32 + [t]) * 32 + [t]
    ids += tokenizer.encode(suffix)
    return ids


def composite_alpha(image: torch.Tensor, mask: torch.Tensor, background: float = 1.0) -> torch.Tensor:
    """Flatten transparency onto a solid background, like upstream's `flatten_alpha`.

    Upstream composites a transparent PNG onto white **before** resizing; ComfyUI's
    LoadImage instead does `img.convert("RGB")` (alpha dropped, leaving whatever RGB the
    file carries - usually black) and hands the alpha back as a separate MASK where
    1.0 = transparent. Without this step a transparent PNG traces a black background
    instead of white, i.e. a different image than the reference implementation sees.

    image: (B,H,W,3) in [0,1]; mask: (B,H,W) or (B,1,H,W), 1 = transparent.
    """
    if mask is None:
        return image
    if image.ndim == 3:
        image = image.unsqueeze(0)
    m = mask.reshape(-1, mask.shape[-2], mask.shape[-1]).to(image.device, torch.float32)
    if m.shape[0] != image.shape[0] and m.shape[0] == 1:
        m = m.expand(image.shape[0], -1, -1)
    if m.shape[1:] != image.shape[1:3]:
        LOG.warning(f"[UnlimitedSVG] mask {tuple(mask.shape)} does not match image "
                    f"{tuple(image.shape)}; ignoring it")
        return image
    alpha = 1.0 - m.unsqueeze(-1)                      # comfy mask is 1 - alpha
    return image * alpha + background * (1.0 - alpha)


def preprocess_image(image: torch.Tensor, size: int = IMAGE_SIZE) -> torch.Tensor:
    """comfy IMAGE (B,H,W,3 in [0,1]) -> (1,3,size,size) normalized, matching upstream.

    The model has exactly one working point (2048^2), so any input shape is normalised here:
    `ImageOps.pad` scales the picture with its aspect ratio preserved until its **long edge is
    exactly 2048**, then centres it on a `size x size` canvas filled with the upstream grey
    (127,127,127 - `int(0.5*255)`, i.e. ~0 in normalized space).  That is byte-for-byte what
    `infer()` does, so a 3:1 panorama and a 1:1000 sliver both end up letterboxed the same way
    the reference implementation would letterbox them.  Upscaling small images is intended
    (upstream does it too: the tower only ever sees 2048^2).

    Upstream saves the padded image as PNG (int8), reopens it, runs ToTensor and
    (x - 0.5) / 0.5; that round trip is reproduced so the pixels are identical.
    """
    from PIL import Image, ImageOps
    import numpy as np

    if image.ndim == 3:
        image = image.unsqueeze(0)
    if image.ndim != 4:
        raise ValueError(f"UnlimitedSVG: expected a (B,H,W,3) IMAGE, got shape {tuple(image.shape)}")
    if image.shape[1] == 3 and image.shape[-1] != 3:   # CHW -> HWC
        image = image.permute(0, 2, 3, 1)
    if image.shape[-1] == 1:                           # greyscale -> RGB
        image = image.expand(-1, -1, -1, 3)
    elif image.shape[-1] != 3:
        LOG.warning(f"[UnlimitedSVG] IMAGE has {image.shape[-1]} channels; using the first 3")
        image = image[..., :3]

    frame = image[0].detach().cpu().float()
    frame = torch.nan_to_num(frame, nan=0.0, posinf=1.0, neginf=0.0).clamp(0, 1)
    arr = (frame * 255.0).round().to(torch.uint8).numpy()
    pil = Image.fromarray(arr, mode="RGB")
    src = pil.size
    if src != (size, size):
        pil = ImageOps.pad(pil, (size, size), method=Image.Resampling.BICUBIC, color=(127, 127, 127))
        LOG.info(f"[UnlimitedSVG] input {src[0]}x{src[1]} -> long edge {size}, letterboxed on grey "
                 f"(scale {min(size / src[0], size / src[1]):.3f})")
    out = torch.from_numpy(np.asarray(pil, dtype="float32") / 255.0)
    out = out.permute(2, 0, 1).unsqueeze(0)
    return (out - 0.5) / 0.5
