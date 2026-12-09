"""Example: python run.py image.jpg --output depth.png"""
import argparse
import cv2
import numpy as np
from src.edgedepth.inference import predict_depth,display_map
from src.edgedepth.geometry import backproject,save_ply
p=argparse.ArgumentParser()
p.add_argument("image");p.add_argument("--output",default="depth.png")
p.add_argument("--depth-npy",help="Load existing prediction instead of model inference")
p.add_argument("--save-npy")
p.add_argument("--ply")
for n in ("fx","fy","cx","cy"):p.add_argument("--"+n,type=float)
a=p.parse_args()
im=cv2.imread(a.image)
if im is None:p.error("Cannot load image")
rgb=cv2.cvtColor(im,cv2.COLOR_BGR2RGB)
d=np.load(a.depth_npy) if a.depth_npy else predict_depth(rgb)
if d.shape!=rgb.shape[:2]:d=cv2.resize(d.astype(np.float32),(rgb.shape[1],rgb.shape[0]))
if a.save_npy:np.save(a.save_npy,d)
cv2.imwrite(a.output,cv2.applyColorMap(display_map(d),cv2.COLORMAP_TURBO))
if a.ply:
    if any(v is None for v in (a.fx,a.fy,a.cx,a.cy)):p.error("--ply requires fx fy cx cy")
    xyz,colors=backproject(d,rgb,a.fx,a.fy,a.cx,a.cy)
    save_ply(a.ply,xyz,colors)
    print("WARNING: relative model depth produces nonmetric points.")
print("Saved",a.output)
