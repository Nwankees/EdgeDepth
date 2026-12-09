"""Pinhole camera backprojection; Z must be metric for metric XYZ."""
import numpy as np

def backproject(depth, colors, fx, fy, cx, cy, stride=2):
    depth=np.asarray(depth,dtype=np.float32)
    colors=np.asarray(colors,dtype=np.uint8)
    if depth.ndim!=2 or colors.shape!=(*depth.shape,3):
        raise ValueError("Expected HxW depth and HxWx3 RGB")
    if fx<=0 or fy<=0 or stride<1:raise ValueError("Invalid intrinsics/stride")
    v,u=np.mgrid[0:depth.shape[0]:stride,0:depth.shape[1]:stride]
    z=depth[::stride,::stride]
    mask=np.isfinite(z)&(z>0)
    xyz=np.stack(((u-cx)*z/fx,(v-cy)*z/fy,z),axis=-1)
    return xyz[mask].reshape(-1,3),colors[::stride,::stride][mask].reshape(-1,3)

def save_ply(path,points,colors):
    points=np.asarray(points);colors=np.asarray(colors)
    if points.shape!=colors.shape or points.ndim!=2 or points.shape[1]!=3:
        raise ValueError("Expected corresponding Nx3 vertices and RGB")
    with open(path,"w",encoding="utf-8") as f:
        f.write(f"ply\nformat ascii 1.0\nelement vertex {len(points)}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        for p,c in zip(points,colors):
            f.write(" ".join(map(str,[*p,*c]))+"\n")
