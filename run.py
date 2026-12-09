"""Run single-image depth estimation and optionally export a point cloud."""

import argparse

import cv2
import numpy as np

from src.edgedepth.geometry import backproject, save_ply
from src.edgedepth.inference import display_map, predict_depth


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", help="Input RGB image")
    parser.add_argument("--output", default="depth.png")
    parser.add_argument("--depth-npy", help="Use a saved depth map instead of inference")
    parser.add_argument("--save-npy", help="Save raw depth predictions")
    parser.add_argument("--ply", help="Optional 3D point-cloud output")

    for parameter in ("fx", "fy", "cx", "cy"):
        parser.add_argument(f"--{parameter}", type=float)

    return parser.parse_args()


def main():
    args = parse_args()

    image_bgr = cv2.imread(args.image)
    if image_bgr is None:
        raise ValueError(f"Could not load image: {args.image}")

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    if args.depth_npy:
        depth = np.load(args.depth_npy)
    else:
        depth = predict_depth(image_rgb)

    # Some depth models return a resolution different from the input image.
    if depth.shape != image_rgb.shape[:2]:
        depth = cv2.resize(
            depth.astype(np.float32),
            (image_rgb.shape[1], image_rgb.shape[0]),
        )

    if args.save_npy:
        np.save(args.save_npy, depth)

    visualization = cv2.applyColorMap(
        display_map(depth),
        cv2.COLORMAP_TURBO,
    )
    cv2.imwrite(args.output, visualization)

    if args.ply:
        intrinsics = (args.fx, args.fy, args.cx, args.cy)
        if any(value is None for value in intrinsics):
            raise ValueError("PLY export requires fx, fy, cx, and cy.")

        usable = np.isfinite(depth) & (depth > 0)
        usable_count = int(np.count_nonzero(usable))
        total_count = depth.size
        if usable_count == 0:
            raise ValueError("No positive finite depth values for backprojection.")

        print(f"Backprojecting {usable_count}/{total_count} positive finite pixels.")
        if usable_count < total_count:
            print("Warning: nonpositive or nonfinite depth samples are discarded.")

        points, colors = backproject(depth, image_rgb, *intrinsics)
        save_ply(args.ply, points, colors)

        print(f"Point cloud saved to {args.ply}")
        print("Warning: relative depth does not provide metric 3D positions.")

    print(f"Depth visualization saved to {args.output}")


if __name__ == "__main__":
    main()
