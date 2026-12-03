# ComfyUI-UnlimitedSVG

[baidu/Unlimited-SVG](https://github.com/baidu/Unlimited-SVG) for ComfyUI: **image → editable SVG**.

# UPdate
* 退化时不再中断，而是采样新的seed重绘，温度默认值改成改成0.5，采样模式推荐用sample
* No longer interrupted during degradation, but sampled new seeds and redrawn them. The default temperature value was changed to 0.5, and the recommended sampling mode is sample  

# Installation

In the ./ComfyUI/custom_nodes directory, run the following:   
```
git clone https://github.com/smthemex/ComfyUI-UnlimitedSVG.git
```

# Model
* 2.1 [fused-Unlimited-SVG](https://huggingface.co/smthem/Unlimited-SVG-comfy) 推荐 fused 140 tok/s      
* 2.2 [origin-Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG)  origin 35 tok/s   
```
--  ComfyUI/models/text_encoders/
    |-- Unlimited-SVG-bf16-fused.safetensors # or int8 or origin
```

# Example
![](https://github.com/smthemex/ComfyUI_UnlimitedSVG/blob/main/example_workflows/example.png)


# Citation
```
@misc{unlimitedsvg2026,
  title  = {Unlimited SVG Works: Trace On -- Projection of Visual Worlds into SVG-Anything},
  author = {Baidu ERNIE, Multimodal Team},
  year   = {2026},
  url    = {https://unlimited-svg.github.io/}
}
```
