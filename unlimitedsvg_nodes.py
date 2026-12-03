"""Unlimited-SVG nodes: image -> editable SVG (autoregressive trace of the picture).

  UnlimitedSVG_Loader   loads the checkpoint into a comfy-TE-core model
                        (llama Llama2_ body + DeepSeek MoE + DeepEncoder tower) and
                        hands out a VRAM-managed ModelPatcher wrapper.
  UnlimitedSVG_Generate encodes the reference image with the native vision tower,
                        splices the 1057 vision tokens into the prompt embeddings and
                        decodes up to `max_tokens` SVG tokens on comfy's KV cache.

Outputs are plain ComfyUI data: the raw model text (STRING), the parsed SVG document
(SVG, feeds the built-in "Save SVG" node) and a rendered preview (IMAGE).
"""

import io as pyio
import logging
import os
import re
import time
import xml.etree.ElementTree as ET

import numpy as np
import torch
from PIL import Image

import folder_paths
import comfy.model_management as mm
from comfy_api.latest import ComfyExtension, io

try:  # native IO.SVG payload (list of BytesIO); what ComfyUI's "Save SVG" node eats
    from comfy_api.latest._util import SVG as SVGData
except ImportError:  # pragma: no cover - fallback for a moved module
    class SVGData:  # minimal duck type: SaveSVGNode only reads `.data`
        def __init__(self, data):
            self.data = data

from .unlimitedsvg_te import (
    EOS_ID,
    IMAGE_SIZE,
    IMAGE_TOKEN_ID,
    composite_alpha,
    UnlimitedSVGModelWrapper,
    build_input_ids,
    load_unlimitedsvg,
    preprocess_image,
)

try:
    import pillow_lunasvg  # noqa: F401  (registers the Pillow SVG plugin)
    HAS_LUNASVG = True
except Exception:  # pragma: no cover
    HAS_LUNASVG = False

_SVG_RE = re.compile(r"<svg\b.*?</svg>", re.DOTALL)
_TAG_RE = re.compile(r"<\s*(/?)\s*([A-Za-z][\w:.-]*)((?:\"[^\"]*\"|'[^']*'|[^>\"'])*?)(/?)\s*>")
LOG = logging.getLogger("UnlimitedSVG")

MAX_SEED = np.iinfo(np.int32).max
OUTPUT_DIR = os.path.join(folder_paths.get_output_directory(), "unlimited_svg")


def _balance_svg(body: str):
    """Append the closing tags the model never got to emit.

    Returns None when the fragment cannot be made into a document that starts at <svg>.
    """
    stack = []
    for m in _TAG_RE.finditer(body):
        closing, name, _attrs, selfclose = m.group(1), m.group(2).lower(), m.group(3), m.group(4)
        if closing:
            if stack and stack[-1] == name:
                stack.pop()
            elif name in stack:                     # tolerate a missing inner close
                while stack and stack.pop() != name:
                    pass
        elif not selfclose:
            stack.append(name)
    if not stack or stack[0] != "svg":
        return None
    return body + "".join(f"</{n}>" for n in reversed(stack))


def _parses(svg: str) -> bool:
    """A document is usable if the renderer can draw it (ET is stricter than browsers)."""
    try:
        ET.fromstring(svg)
        return True
    except ET.ParseError:
        pass
    if not HAS_LUNASVG:
        return False
    try:
        img = Image.open(pyio.BytesIO(svg.encode("utf-8")))
        img.load(scale=0.05)
        return True
    except Exception:
        return False


def extract_svg(text: str):
    """Pull an SVG document out of the model output, repairing a truncated one.

    Returns ``(svg, status)`` with status in {"complete", "repaired", "none"}.

    The decoder is an autoregressive text model: when the token budget runs out mid-path the
    output stops inside an element and never closes ``</svg>``. Handing that fragment to SaveSVG
    produces a file no renderer can open (the UI then shows "image does not exist"), so the
    fragment is trimmed back to its last complete tag and the open elements are closed.
    """
    match = _SVG_RE.search(text)
    if match is not None:
        svg = match.group()
        if _parses(svg):
            return svg, "complete"
        body = svg
    else:
        start = text.find("<svg")
        if start < 0 or not text[start:].strip():
            return None, "none"
        body = text[start:]

    # drop the trailing partial tag, then close whatever is still open
    cut = body.rfind(">")
    if cut < 0:
        return None, "none"
    body = body[:cut + 1]
    for _ in range(64):                              # tolerate a few broken elements at the end
        repaired = _balance_svg(body)
        if repaired is not None and _parses(repaired):
            return repaired, "repaired"
        cut = body.rfind(">", 0, max(0, len(body) - 1))
        if cut < 0:
            break
        body = body[:cut + 1]
    return None, "none"



def _placeholder_svg(message: str) -> str:
    """A valid document to hand downstream when nothing could be salvaged.

    SaveSVG writes whatever bytes it receives; an empty or unclosed document makes the editor
    show "image does not exist" with no hint of why, so this renders the reason instead.
    """
    esc = (message.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="1024" '
        'viewBox="0 0 1024 1024">\n'
        '  <rect width="1024" height="1024" fill="#ffffff"/>\n'
        '  <rect x="112" y="422" width="800" height="180" rx="12" fill="#fff4f4" '
        'stroke="#d33" stroke-width="3"/>\n'
        f'  <text x="512" y="492" font-family="sans-serif" font-size="34" fill="#b00000" '
        f'text-anchor="middle">{esc}</text>\n'
        '  <text x="512" y="548" font-family="sans-serif" font-size="22" fill="#555" '
        'text-anchor="middle">raw model output: output/unlimited_svg/*.txt</text>\n'
        '</svg>'
    )


def _zero_guard_ids(tokenizer) -> set:
    """Token ids the degenerate loop is made of: "0" and its separator / comma variants."""
    ids = set()
    for text in ("0", " 0", "0 ", ",", " 0 ", "00"):
        ids.update(tokenizer.encode(text))
    return ids


def _max_zero_window(ids, zero_set, window=32) -> int:
    """Largest count of zero-ish tokens in any sliding window (5 = healthy, 24+ = loop)."""
    best = 0
    for i in range(0, max(0, len(ids) - window + 1)):
        best = max(best, sum(1 for t in ids[i:i + window] if t in zero_set))
    return best


def _banner(img, text: str):
    """Draw a red warning strip on the preview so truncation/loops are visible without the log."""
    from PIL import ImageDraw
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, img.width, 46], fill=(176, 32, 32))
    d.text((14, 16), text, fill=(255, 255, 255))
    return img


def render_svg(svg_str: str, size: int = 1024):
    if not HAS_LUNASVG or not svg_str:
        return None
    try:
        img = Image.open(pyio.BytesIO(svg_str.encode("utf-8")))
        img.load(scale=float(size) / float(img.size[0]))
        rgba = img.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.split()[3])
        return bg
    except Exception as e:
        LOG.warning(f"[UnlimitedSVG] SVG render failed: {type(e).__name__}: {e}")
        return None


def pil_to_tensor(img):
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0)


def _save_debug(text: str, svg: str):
    try:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        with open(os.path.join(OUTPUT_DIR, f"{stamp}.txt"), "w", encoding="utf-8") as f:
            f.write(text)
        if svg:
            with open(os.path.join(OUTPUT_DIR, f"{stamp}.svg"), "w", encoding="utf-8") as f:
                f.write(svg)
        return stamp
    except Exception as e:
        LOG.warning(f"[UnlimitedSVG] could not write debug files: {e}")
        return None


# --------------------------------------------------------------------------- #
# nodes
# --------------------------------------------------------------------------- #
class UnlimitedSVG_Loader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        files = folder_paths.get_filename_list("text_encoders")
        options = ["none"] + [f for f in files if f.endswith(".safetensors")]
        default = next((n for n in options if "unlimited" in os.path.basename(n).lower()), "none")
        return io.Schema(
            node_id="UnlimitedSVG_Loader",
            display_name="Unlimited SVG Loader",
            category="UnlimitedSVG",
            description="Loads an Unlimited-SVG checkpoint (models/text_encoders) onto "
                        "ComfyUI's text-encoder core: llama body + DeepSeek MoE + DeepEncoder "
                        "(SAM-B + CLIP-L). int8 / fp8 and fused-expert checkpoints are picked "
                        "up automatically from the file's own keys: fused expert banks are "
                        "~2x faster than per-expert, and an int8 bank build trades ~12% decode "
                        "speed for ~2.2 GB less VRAM. Nothing to switch here.",
            inputs=[
                io.Combo.Input("ckpt", options=options, default=default,
                               tooltip="Unlimited-SVG safetensors from ComfyUI/models/text_encoders. "
                                       "A *-fused file (experts exported as fused banks) runs the "
                                       "faster dispatch; the plain export keeps the per-expert "
                                       "path. The log line reports fused_experts=True/False."),
                io.Combo.Input("dtype", options=["auto", "bf16", "fp16", "fp32"], default="auto",
                               tooltip="auto = bf16 on Ampere+ GPUs. fp16 is only for cards "
                                       "without bf16; the weights are bf16, so bf16 is the match."),
            ],
            outputs=[io.Custom("UNLIMITEDSVG_MODEL").Output(display_name="model")],
        )

    @classmethod
    def execute(cls, ckpt, dtype) -> io.NodeOutput:
        if ckpt == "none":
            raise ValueError("UnlimitedSVG_Loader: pick a checkpoint from models/text_encoders")
        path = folder_paths.get_full_path("text_encoders", ckpt)
        wrapper = load_unlimitedsvg(path, dtype)
        return io.NodeOutput(wrapper)


class UnlimitedSVG_Generate(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="UnlimitedSVG_Generate",
            display_name="Unlimited SVG Generate",
            category="UnlimitedSVG",
            description="Traces the input image as an editable SVG. The image is padded to "
                        "2048x2048 on grey (as upstream) and compressed into 1057 vision tokens.",
            inputs=[
                io.Custom("UNLIMITEDSVG_MODEL").Input("model"),
                io.Image.Input("image", tooltip="Image to vectorise. Any size: the long edge is "
                                                "scaled to 2048 with the aspect ratio kept, then "
                                                "centred on a grey 2048x2048 canvas (as upstream). "
                                                "A batch produces one SVG per image."),
                io.Mask.Input("mask", optional=True,
                              tooltip="Optional alpha from a transparent PNG (LoadImage's MASK "
                                      "output). Upstream composites transparency onto white "
                                      "before tracing; without it ComfyUI's dropped alpha "
                                      "(usually black) is what the model sees."),
                io.Int.Input("max_tokens", default=16384, min=256, max=31000, step=256,
                             tooltip="Hard cap on generated tokens. Complex photos can use "
                                     "10k+; a plain icon or chart usually finishes in 1-3k."),
                io.Int.Input("no_repeat_ngram_size", default=35, min=0, max=200, step=1,
                             tooltip="Bans repeating an n-gram (upstream eval uses 35). This is "
                                     "what stops the model from looping on long traces; 0 disables."),
                io.Boolean.Input("auto_rescue", default=True,
                                 tooltip="The maintainer's fix for the all-zero collapse: every N "
                                         "tokens (and immediately when the zero density spikes) cut "
                                         "the collapsed tail, drop repeated trajectories / "
                                         "zero-area elements, re-prefill the cleaned prefix and "
                                         "continue with a NEW seed at t=0.5. Costs one prefill per "
                                         "rescue (~0.5-2 s); a rescue only happens when the text "
                                         "actually needed repair. Turn off for a fully "
                                         "deterministic greedy run."),
                io.Int.Input("cleanup_every", default=512, min=0, max=8192, step=64,
                             display_mode=io.NumberDisplay.number,
                             tooltip="How often the rescue pass looks at the text (0 = only when "
                                     "the zero-density detector fires). It is a no-op unless "
                                     "something is corrupt, so smaller values are cheap."),
                io.Combo.Input("sampling", options=["greedy", "sample"], default="sample",
                               tooltip="sample (default, t=0.5) is what the model's authors "
                                       "recommend for illustrations: greedy repeats the same "
                                       "trajectory and can collapse into a zero-coordinate loop. "
                                       "greedy is deterministic and slightly crisper for CAD / "
                                       "charts / exact detail. A rescue switches the rest of the "
                                       "run to sampling anyway - a new seed cannot move a greedy "
                                       "trajectory."),
                io.Float.Input("temperature", default=0.5, min=0.0, max=2.0, step=0.01,
                               display_mode=io.NumberDisplay.number,
                               tooltip="Only used by 'sample'. 0.5 is the authors' "
                                       "recommendation for illustrations; 0-0.3 keeps geometry "
                                       "exact, 0.5-0.8 keeps traces from looping."),
                io.Float.Input("rescue_temperature", default=0.5, min=0.05, max=1.5, step=0.01,
                               display_mode=io.NumberDisplay.number,
                               tooltip="Temperature used by the rest of the run once a rescue "
                                       "fires. Only matters when 'sampling' is greedy."),
                io.Float.Input("top_p", default=0.9, min=0.0, max=1.0, step=0.01,
                               display_mode=io.NumberDisplay.number),
                io.Int.Input("top_k", default=50, min=0, max=1000, step=1,
                             display_mode=io.NumberDisplay.number),
                io.Float.Input("repetition_penalty", default=1.0, min=0.5, max=3.0, step=0.01,
                               display_mode=io.NumberDisplay.number,
                               tooltip="1.0 = off (upstream). Values >1 discourage reusing "
                                       "tokens; >1.15 visibly distorts coordinates."),
                io.Int.Input("seed", default=0, min=0, max=MAX_SEED, control_after_generate="randomize"),
                io.Int.Input("preview_size", default=1024, min=128, max=4096, step=64,
                             display_mode=io.NumberDisplay.number,
                             tooltip="Pixel size of the rendered IMAGE preview"),
                io.Int.Input("spec_draft", default=0, min=0, max=8, step=1,
                             display_mode=io.NumberDisplay.number,
                             tooltip="n-gram speculative decoding: draft this many tokens from the "
                                     "most recent earlier occurrence of the last 3 tokens, verify "
                                     "them in one forward. 0 = off. Greedy only, and it replaces "
                                     "fast_decode when > 0 (the two paths are different caches). "
                                     "Helps most on repetitive patterns (paths, coordinate runs); "
                                     "4 is a good default if you turn it on."),
                io.Boolean.Input("fast_decode", default=True,
                                 tooltip="Capture one decode step into a CUDA graph (~4x faster: "
                                         "6 ms/token vs 26 ms on a 4070). Costs "
                                         "prompt+max_tokens KV slots up front (~1 GB at 16k) and "
                                         "needs flash_attention_decode; silently falls back to "
                                         "the eager loop if capture fails. Output is bit-identical."),
            ],
            outputs=[
                io.String.Output(display_name="text"),
                io.SVG.Output(display_name="svg"),
                io.Image.Output(display_name="image"),
            ],
        )

    @classmethod
    def execute(cls, model, image, max_tokens, no_repeat_ngram_size, auto_rescue,
                cleanup_every, sampling, temperature, rescue_temperature,
                top_p, top_k, repetition_penalty, seed, preview_size, fast_decode,
                spec_draft, mask=None) -> io.NodeOutput:
        wrapper: UnlimitedSVGModelWrapper = model
        te = wrapper.te
        mm.load_models_gpu([wrapper.patcher])

        dtype = wrapper.execution_dtype()
        input_ids = build_input_ids(wrapper.tokenizer)
        prompt_ids = torch.tensor(input_ids, dtype=torch.long)
        start = input_ids.index(IMAGE_TOKEN_ID)
        n_img = input_ids.count(IMAGE_TOKEN_ID)
        do_sample = sampling == "sample" and temperature > 0.0

        if image.ndim == 3:
            image = image.unsqueeze(0)
        batch = image.shape[0]

        texts, svgs, previews = [], [], []
        for idx in range(batch):
            one = image[idx:idx + 1]
            if isinstance(mask, torch.Tensor):
                m = mask[idx:idx + 1] if mask.shape[0] > idx else mask[0:1]
                one = composite_alpha(one, m)
                LOG.info(f"[UnlimitedSVG] image {idx + 1}/{batch}: alpha flattened onto white "
                         f"(mask {tuple(m.shape)})")

            t0 = time.time()
            with torch.inference_mode():
                pix = preprocess_image(one, IMAGE_SIZE)
                torch.cuda.reset_peak_memory_stats()
                vision_tokens = te.model.encode_image(pix, wrapper.device, dtype)
                t_vision = time.time() - t0
                peak = torch.cuda.max_memory_allocated() / 1e9
                LOG.info(f"[UnlimitedSVG] image {idx + 1}/{batch}: vision {tuple(pix.shape)} -> "
                         f"{tuple(vision_tokens.shape)} in {t_vision:.1f}s, peak {peak:.2f} GB")

                if n_img != vision_tokens.shape[0]:
                    raise ValueError(f"prompt has {n_img} image tokens but the tower produced "
                                     f"{vision_tokens.shape[0]}")
                embeds = te.model.embed_tokens(prompt_ids.unsqueeze(0).to(wrapper.device),
                                              out_dtype=dtype)
                embeds[0, start:start + n_img] = vision_tokens.to(embeds.dtype)
                embeds = embeds.clone()  # comfy's blocks write their output in place

                # the vision pass peaks ~7 GB; comfy may have evicted part of the decoder to
                # make room, and a capture cannot fetch weights from CPU mid-graph
                mm.load_models_gpu([wrapper.patcher])
                t1 = time.time()
                stats = {}
                ids = te.generate(
                    embeds=embeds,
                    do_sample=do_sample,
                    max_length=max_tokens,
                    temperature=temperature if do_sample else 0.0,
                    top_k=top_k,
                    top_p=top_p,
                    min_p=0.0,
                    repetition_penalty=repetition_penalty,
                    no_repeat_ngram_size=no_repeat_ngram_size,
                    seed=seed,
                    stop_tokens=[EOS_ID],
                    execution_dtype=dtype,
                    prompt_ids=input_ids,
                    zero_guard_ids=_zero_guard_ids(wrapper.tokenizer),
                    stats=stats,
                    graph=fast_decode,
                    spec_draft=spec_draft,
                    tokenizer=wrapper.tokenizer,
                    cleanup_every=cleanup_every if auto_rescue else 0,
                    auto_rescue=auto_rescue,
                    rescue_temp=rescue_temperature,
                )
                t_gen = time.time() - t1

            raw = wrapper.tokenizer.decode(ids)
            svg, status = extract_svg(raw)
            n_tok = len(ids)
            zero_ids = _zero_guard_ids(wrapper.tokenizer)
            zero_peak = _max_zero_window(ids, zero_ids)
            hit_cap = n_tok >= max_tokens
            degenerate = bool(stats.get("degenerate_stop")) or stats.get("guard_bans", 0) > 0 \
                or zero_peak >= 24
            stamp = _save_debug(raw, svg) if (status != "complete" or degenerate) else None
            dump = f"{OUTPUT_DIR}/{stamp}.txt" if stamp else "(clean run, nothing dumped)"
            LOG.info(f"[UnlimitedSVG] image {idx + 1}/{batch}: {n_tok} tokens in {t_gen:.1f}s "
                     f"({n_tok / max(t_gen, 1e-6):.1f} tok/s), svg {status}, "
                     f"{len(svg or '')} chars, zero-peak {zero_peak}/32"
                     + (f", guard bans {stats.get('guard_bans')}" if stats.get("guard_bans") else "")
                     + (f", rescues {stats.get('rescues')}" if stats.get("rescues") else ""))
            if hit_cap:
                LOG.warning(
                    f"[UnlimitedSVG] TRUNCATED: hit max_tokens={max_tokens} before </svg> - the "
                    f"drawing is cut off. Raise max_tokens (detailed/photographic inputs can "
                    f"need 12k-20k; upstream's own budget is 30000). Raw text: {dump}")
            rescues = int(stats.get("rescues") or 0)
            if degenerate and not rescues:
                first_ban = stats.get("first_ban")
                at = f" at ~token {first_ban}" if first_ban is not None else ""
                LOG.warning(
                    "[UnlimitedSVG] DEGENERATE OUTPUT: the model fell into a zero-coordinate "
                    f"repetition loop{at} - elements after it are corrupt (a known failure mode "
                    "on complex illustrations, not truncation). Turn on auto_rescue, or try "
                    f"sampling mode / a different seed; raw text: {dump}")
            elif rescues:
                LOG.info(f"[UnlimitedSVG] the degenerate run was repaired {rescues}x - the "
                         "collapsed tails and repeated trajectories were removed, so the drawing "
                         "may still be missing whatever the loop ate")
            if status == "repaired":
                LOG.warning("[UnlimitedSVG] output stopped before </svg>; closed the open "
                            "elements so the partial result is still a valid document")
            elif status == "none":
                LOG.warning("[UnlimitedSVG] no usable SVG in the model output; raw text: "
                            f"{OUTPUT_DIR}/{stamp}.txt")
            if svg is None:
                svg = _placeholder_svg("Incomplete SVG - see the log / raw text dump")

            texts.append(raw)
            svgs.append(svg)
            preview = render_svg(svg, preview_size) if svg else None
            if preview is not None:
                if hit_cap:
                    preview = _banner(preview, "TRUNCATED - raise max_tokens and rerun")
                elif degenerate:
                    preview = _banner(preview, "DEGENERATE OUTPUT - model repetition loop, see log")
            previews.append(pil_to_tensor(preview) if preview is not None
                            else torch.ones((1, 64, 64, 3)))

        mm.soft_empty_cache()
        svg_payload = SVGData([pyio.BytesIO(s.encode("utf-8")) for s in svgs])
        preview_t = torch.cat(previews, dim=0) if len(previews) > 1 else previews[0]
        return io.NodeOutput("\n\n".join(texts), svg_payload, preview_t)


class UnlimitedSVG_Extension(ComfyExtension):
    async def get_node_list(self):
        return [UnlimitedSVG_Loader, UnlimitedSVG_Generate]


async def comfy_entrypoint() -> UnlimitedSVG_Extension:
    return UnlimitedSVG_Extension()
