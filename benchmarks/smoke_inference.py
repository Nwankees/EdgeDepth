"""Run pretrained inference on a real photograph and report CPU timing.

This is a smoke test, not a depth-accuracy benchmark.
"""
import json
import time

import numpy as np
from skimage import data

from src.edgedepth.inference import predict_depth


def main():
    image = data.astronaut()  # Bundled, real RGB photograph.
    start = time.perf_counter()
    depth = predict_depth(image)
    seconds = time.perf_counter() - start

    if depth.shape != image.shape[:2]:
        raise AssertionError(f"Wrong depth shape: {depth.shape}")
    if not np.isfinite(depth).all():
        raise AssertionError("Predicted depth contains NaN/Infinity.")
    if np.ptp(depth) <= 1e-8:
        raise AssertionError("Predicted depth is constant.")

    result = {
        "source": "scikit-image astronaut photograph",
        "image_height": image.shape[0],
        "image_width": image.shape[1],
        "model": "depth-anything/Depth-Anything-V2-Small-hf",
        "elapsed_seconds_including_model_load": round(seconds, 2),
        "min_predicted_depth": float(np.min(depth)),
        "max_predicted_depth": float(np.max(depth)),
        "finite_pixels": int(np.isfinite(depth).sum()),
        "status": "passed",
    }
    print("EDGEDEPTH_SMOKE=" + json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
