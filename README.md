# ComfyUI-UnlimitedSVG

[baidu/Unlimited-SVG](https://github.com/baidu/Unlimited-SVG) for ComfyUI: **image → editable SVG**.


# Installation

In the ./ComfyUI/custom_nodes directory, run the following:   
```
git clone https://github.com/smthemex/ComfyUI-UnlimitedSVG.git
```

# Model
* 2.1 [fused-Unlimited-SVG](https://huggingface.co/smthem/Unlimited-SVG-comfy)  
* 2.2 [origin-Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG)
* fused 140 tok/s，origin 35 tok/s
```
--  ComfyUI/models/text_encoders/
    |-- Unlimited-SVG-bf16-fused.safetensors # or int8 or origin
```

# Example
![](https://github.com/smthemex/ComfyUI-UnlimitedSVG/blob/main/example_workflows/example.png)


# Citation
```
@misc{unlimitedsvg2026,
  title  = {Unlimited SVG Works: Trace On -- Projection of Visual Worlds into SVG-Anything},
  author = {Baidu ERNIE, Multimodal Team},
  year   = {2026},
  url    = {https://unlimited-svg.github.io/}
}
```
