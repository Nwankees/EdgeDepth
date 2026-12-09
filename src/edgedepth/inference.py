"""Optional transformer depth inference; first use downloads model weights."""
import numpy as np

def predict_depth(image_rgb,model="depth-anything/Depth-Anything-V2-Small-hf"):
    try:
        import torch
        from transformers import pipeline
        from PIL import Image
    except ImportError as e:
        raise RuntimeError("Install torch, transformers, pillow") from e
    pipe=pipeline("depth-estimation",model=model,device=0 if torch.cuda.is_available() else -1)
    return np.asarray(pipe(Image.fromarray(image_rgb))["predicted_depth"].detach().cpu(),dtype=np.float32)

def display_map(depth):
    d=np.asarray(depth,dtype=np.float32)
    good=np.isfinite(d)
    output=np.zeros(d.shape,dtype=np.uint8)
    if not good.any():return output
    low,high=np.min(d[good]),np.max(d[good])
    if high>low:output[good]=np.clip((d[good]-low)/(high-low)*255,0,255).astype(np.uint8)
    return output
