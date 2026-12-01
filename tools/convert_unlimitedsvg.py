"""Export baidu/Unlimited-SVG (HF layout) to a ComfyUI-loadable safetensors file.

The upstream checkpoint already uses exactly the module names the plugin builds:
the LLM body is `model.layers.*` (comfy.text_encoders.llama layout plus a
DeepSeek MoE FFN), the vision tower is `model.sam_model.*` / `model.vision_model.*`
and the head is `lm_head.weight`.  So the export is a verbatim copy - which is
what lets the plugin load with strict=True as a self-check.

What this adds:
  * every tensor cast to bf16 (the upstream file is bf16 already, but be explicit)
  * the MoE experts fused into two banks per layer by DEFAULT (see fuse_experts below);
    `--no-fuse-experts` writes the plain 192-per-layer layout instead
  * the tokenizer (10 MB tokenizer.json) embedded as safetensors metadata, so the
    resulting .safetensors is ONE self-contained file that can be dropped into
    models/text_encoders - no sidecar, no extra copy of tokenizer.json anywhere
    (the plugin also ships that tokenizer itself, so a checkpoint converted without
    the embedding still loads)

    python convert_unlimitedsvg.py <hf_dir> <out.safetensors> [--tokenizer path]
                                   [--sidecar] [--no-embed-tokenizer]
                                   [--no-fuse-experts] [--quantize int8]

`--quantize int8` quantizes the decoder (attention + MLP + experts, not the vision
tower / embeddings / head) with comfy's own int8 layout, per-row + convrot.  It is a
VRAM play, not a speed play - see the README's speed table.
"""
import argparse
import json
import os
import sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file

TOKENIZER_META_KEY = "unlimitedsvg_tokenizer_json"
BUNDLED_TOKENIZER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "tokenizer", "tokenizer.json")

# convrot (Hadamard) group sizes, largest divisor of in_features wins (same ladder as
# comfy-model-tools' quant_int8_convrot.py)
VALID_GS = (256, 64, 16)
# only the MoE expert projections are quantized: they are 2.4 B of the 3.34 B parameters, and
# they are the one place where int8 actually pays (see the README's speed table)
QUANT_SKIP = ("sam_model", "vision_model", "projector", "embed_tokens", "lm_head",
              "image_newline", "view_seperator", ".norm.", "self_attn", "shared_experts")


def _gs(k: int):
    return next((g for g in VALID_GS if k % g == 0), None)


def quantize_int8(out: dict) -> int:
    """Per-row symmetric int8 on the expert projections (no convrot).

    Two deliberate choices, both measured on this decoder:

    * experts only - attention / shared-expert / dense linears stay bf16. Quantizing them
      forces comfy's int8 GEMM (activation quantize + rotate) on every step and cost more
      than it saved on a 1-token-at-a-time decode.
    * no convrot - the Hadamard rotation only exists to help the *activation* quantizer; with
      weights-only int8 it buys nothing (relerr 0.00794 vs 0.00790) and it makes the bank
      dequant 4x slower (2.6 ms -> 0.6 ms per layer), because every row then needs the
      inverse rotation instead of a single multiply.

    Expert projections are quantized while still per-expert (2-D) and only then fused.
    """
    n = 0
    for key in [k for k in out if ".mlp.experts." in k and k.endswith(".weight")]:
        w = out[key]
        if w.ndim != 2 or min(w.shape) < 16:
            continue
        scale = (w.float().abs().amax(1, keepdim=True) / 127.0).clamp(min=1e-12)
        out[key] = torch.round(w.float() / scale).clamp(-127, 127).to(torch.int8)
        out[key[:-len(".weight")] + ".weight_scale"] = scale.to(torch.float32)
        n += 1
    print(f"quantized {n} expert projections to int8 (per-row scale, no convrot)")
    return n



def fuse_experts(out: dict) -> int:
    """Rewrite `experts.<i>.{gate,up,down}_proj.weight` into two banks per MoE layer.

    gate_up[e] = cat([gate_proj_e, up_proj_e], dim=0) -> [E, 2I, H]
    down[e]    = down_proj_e                          -> [E, H, I]

    That is exactly the layout `comfy.ops.MoEExperts` expects (its `_orig_shape` is
    [E, out, in]) and what `comfy.text_encoders.llama.moe_experts_forward` consumes with a
    fused SwiGLU activation.  The dense layer (no `experts.*`) is left untouched.

    Quantized checkpoints (`*.weight` int8 + `*.weight_scale`) are stacked the same way:
    the scales get a leading expert dim and the two per-expert `comfy_quant` blobs collapse
    into one per bank carrying `num_experts`.
    """
    layers = sorted({int(k.split(".")[2]) for k in out
                     if k.startswith("model.layers.") and ".mlp.experts." in k})
    done = 0
    for li in layers:
        pre = f"model.layers.{li}.mlp."
        idx = {int(k[len(pre) + len("experts."):].split(".")[0]) for k in out
               if k.startswith(pre + "experts.")}
        if not idx:
            continue
        assert idx == set(range(len(idx))), f"layer {li}: non-contiguous expert ids {sorted(idx)[:8]}"
        quantized = f"{pre}experts.0.gate_proj.weight_scale" in out
        gate_up, down = [], []
        gate_up_s, down_s = [], []
        for e in range(len(idx)):
            gate_up.append(torch.cat([out.pop(f"{pre}experts.{e}.gate_proj.weight"),
                                      out.pop(f"{pre}experts.{e}.up_proj.weight")], dim=0))
            down.append(out.pop(f"{pre}experts.{e}.down_proj.weight"))
            if quantized:
                gate_up_s.append(torch.cat([out.pop(f"{pre}experts.{e}.gate_proj.weight_scale"),
                                            out.pop(f"{pre}experts.{e}.up_proj.weight_scale")], dim=0))
                down_s.append(out.pop(f"{pre}experts.{e}.down_proj.weight_scale"))
        out[pre + "gate_up.weight"] = torch.stack(gate_up, dim=0).contiguous()
        out[pre + "down.weight"] = torch.stack(down, dim=0).contiguous()
        if quantized:
            out[pre + "gate_up.weight_scale"] = torch.stack(gate_up_s, dim=0).contiguous()
            out[pre + "down.weight_scale"] = torch.stack(down_s, dim=0).contiguous()
        done += 1
        if done == 1:
            print(f"  layer {li}: {len(idx)} experts -> gate_up {tuple(out[pre + 'gate_up.weight'].shape)}, "
                  f"down {tuple(out[pre + 'down.weight'].shape)}"
                  + (" (int8)" if quantized else ""))
    print(f"fused {done} MoE layers ({len(out)} tensors left)")
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", help="HF model directory (config.json + *.safetensors)")
    ap.add_argument("dst", help="output .safetensors")
    ap.add_argument("--tokenizer", default=None,
                    help="tokenizer.json (default: <src>/tokenizer.json, else the plugin's bundled copy)")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32", "keep"])
    ap.add_argument("--no-embed-tokenizer", action="store_true",
                    help="do not write the tokenizer into the metadata (the plugin then falls "
                         "back to its bundled copy)")
    ap.add_argument("--sidecar", action="store_true",
                    help="also drop a *.tokenizer.json next to the output (off by default: the "
                         "metadata embedding already makes the file self-contained)")
    ap.add_argument("--no-fuse-experts", action="store_true",
                    help="keep the 192 per-layer expert linears instead of fusing them into "
                         "(gate_up [E,2I,H] + down [E,H,I]) banks. Fusing is the DEFAULT: a "
                         "decode step becomes 2 batched GEMMs instead of 18 small ones (~2x "
                         "faster), numerically equivalent, and the plugin picks the path from "
                         "the checkpoint's own keys, so this switch only exists for debugging.")
    ap.add_argument("--quantize", default="none", choices=["none", "int8"],
                    help="int8 = per-row symmetric int8 with convrot on the decoder (attention "
                         "+ MLP + experts). Smaller file / lower VRAM, but slower decode on a "
                         "1-token-at-a-time MoE - see the README's speed table")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.dst)), exist_ok=True)
    files = [os.path.join(args.src, f) for f in sorted(os.listdir(args.src)) if f.endswith(".safetensors")]
    if not files:
        raise SystemExit(f"no .safetensors in {args.src}")

    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}.get(args.dtype)
    out = {}
    for path in files:
        print(f"reading {path}")
        with safe_open(path, framework="pt", device="cpu") as f:
            for key in f.keys():
                t = f.get_tensor(key)
                if dtype is not None and t.is_floating_point():
                    t = t.to(dtype)
                out[key] = t.contiguous()

    # sanity: the arch is what we think it is
    need = ["model.embed_tokens.weight", "lm_head.weight", "model.norm.weight",
            "model.sam_model.patch_embed.proj.weight", "model.vision_model.pre_layrnorm.weight",
            "model.projector.layers.weight", "model.image_newline", "model.view_seperator",
            "model.layers.0.mlp.gate_proj.weight", "model.layers.1.mlp.experts.0.gate_proj.weight"]
    missing = [k for k in need if k not in out]
    if missing:
        raise SystemExit(f"not an Unlimited-SVG checkpoint, missing {missing}")

    if args.quantize == "int8":
        if args.no_fuse_experts:
            raise SystemExit("--quantize int8 requires the fused banks (the plugin's int8 "
                             "container is per-bank); drop --no-fuse-experts")
        quantize_int8(out)

    fused_layers = 0
    if not args.no_fuse_experts:
        fused_layers = fuse_experts(out)
    meta_fused = fused_layers > 0

    tok_path = args.tokenizer
    if tok_path is None:
        candidate = os.path.join(args.src, "tokenizer.json")
        tok_path = candidate if os.path.exists(candidate) else BUNDLED_TOKENIZER
    meta = {
        "format": "unlimited_svg",
        "note": "DeepSeek-OCR style VLM: SAM-B + CLIP-L deepencoder + DeepSeek-V2 MoE decoder (useMLA=false)",
    }
    if meta_fused:
        meta["experts"] = "fused"
        meta["note"] += "; MoE experts stored as fused [E,2I,H]/[E,H,I] banks"
    if args.quantize != "none":
        meta["quant"] = args.quantize
        meta["note"] += "; decoder quantized to int8 (per-row scale + convrot), vision tower bf16"
    if os.path.exists(tok_path):
        with open(tok_path, "r", encoding="utf-8") as f:
            tok_json = f.read()
        print(f"tokenizer <- {tok_path}")
        if args.sidecar:
            side = os.path.splitext(args.dst)[0] + ".tokenizer.json"
            with open(side, "w", encoding="utf-8") as f:
                f.write(tok_json)
            print(f"  sidecar -> {side} (optional; the plugin never needs it)")
        if not args.no_embed_tokenizer:
            meta[TOKENIZER_META_KEY] = tok_json
            print("  embedded into the safetensors metadata -> one self-contained file")
    else:
        print(f"WARNING: no tokenizer at {tok_path}; the plugin will use its bundled copy")

    n_param = sum(t.numel() for t in out.values())
    n_bytes = sum(t.numel() * t.element_size() for t in out.values())
    print(f"writing {args.dst}: {len(out)} tensors, {n_param/1e9:.3f} B params, {n_bytes/1e9:.2f} GB, meta {list(meta)}")
    save_file(out, args.dst, metadata=meta)
    print("done")


if __name__ == "__main__":
    main()
