"""Backproject a depth map into a colored 3D point cloud."""

import numpy as np


def backproject(depth, colors, fx, fy, cx, cy, stride=2):
    """Convert camera-space depth and RGB pixels into 3D coordinates.

    Depth must be in real-world units to produce metric coordinates.
    Relative depth estimates produce only relative 3D coordinates.
    """
    depth = np.asarray(depth, dtype=np.float32)
    colors = np.asarray(colors, dtype=np.uint8)

    if depth.ndim != 2 or colors.shape != (*depth.shape, 3):
        raise ValueError("Expected HxW depth and HxWx3 RGB arrays.")

    if fx <= 0 or fy <= 0 or stride < 1:
        raise ValueError("Focal lengths and pixel stride must be positive.")

    image_height, image_width = depth.shape
    rows, columns = np.mgrid[
        0:image_height:stride,
        0:image_width:stride,
    ]
    sampled_depth = depth[::stride, ::stride]

    # Invalid or nonpositive depths cannot be backprojected.
    valid = np.isfinite(sampled_depth) & (sampled_depth > 0)

    x = (columns - cx) * sampled_depth / fx
    y = (rows - cy) * sampled_depth / fy
    z = sampled_depth

    points = np.stack([x, y, z], axis=-1)
    sampled_colors = colors[::stride, ::stride]

    return points[valid], sampled_colors[valid]


def save_ply(path, points, colors):
    """Write a colored ASCII PLY point cloud."""
    points = np.asarray(points)
    colors = np.asarray(colors)

    if (
        points.ndim != 2
        or points.shape[1] != 3
        or points.shape != colors.shape
    ):
        raise ValueError("Expected matching Nx3 coordinates and RGB colors.")

    with open(path, "w", encoding="utf-8") as output:
        output.write("ply\n")
        output.write("format ascii 1.0\n")
        output.write(f"element vertex {len(points)}\n")
        output.write("property float x\n")
        output.write("property float y\n")
        output.write("property float z\n")
        output.write("property uchar red\n")
        output.write("property uchar green\n")
        output.write("property uchar blue\n")
        output.write("end_header\n")

        for point, color in zip(points, colors):
            x, y, z = point
            red, green, blue = color
            output.write(f"{x} {y} {z} {red} {green} {blue}\n")
