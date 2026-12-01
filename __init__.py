"""Unlimited SVG (baidu/Unlimited-SVG) for ComfyUI.

Image -> editable SVG, fully on ComfyUI's own text-encoder core: the llama body with
KV cache and attention dispatch, comfy's quantised Linear/Conv2d ops, the ModelPatcher
load/offload path.  No ComfyUI source file is modified and only torch (+ the tokenizers
package ComfyUI already depends on) is required.

Nodes are registered through the modern `comfy_entrypoint` extension API; do NOT add a
`NODE_CLASS_MAPPINGS` here - ComfyUI prefers that attribute when present and would then
ignore the entrypoint.
"""

from .unlimitedsvg_nodes import UnlimitedSVG_Extension, comfy_entrypoint  # noqa: F401

__all__ = ["comfy_entrypoint", "UnlimitedSVG_Extension"]
