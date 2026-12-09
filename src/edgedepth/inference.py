"""Single-image depth prediction with an optional pretrained model."""

import numpy as np


DEFAULT_MODEL = "depth-anything/Depth-Anything-V2-Small-hf"


def predict_depth(image_rgb, model=DEFAULT_MODEL):
    """Predict relative depth using a Hugging Face model.

    Model weights are downloaded on first use if they are not cached.
    """
    try:
        import torch
        from PIL import Image
        from transformers import pipeline
    except ImportError as error:
        raise RuntimeError(
            "Depth inference requires torch, transformers, and pillow."
        ) from error

    device = 0 if torch.cuda.is_available() else -1

    estimator = pipeline(
        task="depth-estimation",
        model=model,
        device=device,
    )

    prediction = estimator(Image.fromarray(image_rgb))
    depth_tensor = prediction["predicted_depth"]

    return np.asarray(
        depth_tensor.detach().cpu(),
        dtype=np.float32,
    )


def display_map(depth):
    """Normalize depth to an 8-bit image for visualization only."""
    depth = np.asarray(depth, dtype=np.float32)

    valid = np.isfinite(depth)
    normalized = np.zeros(depth.shape, dtype=np.uint8)

    if not valid.any():
        return normalized

    minimum = np.min(depth[valid])
    maximum = np.max(depth[valid])

    if maximum > minimum:
        values = (depth[valid] - minimum) / (maximum - minimum)
        normalized[valid] = np.clip(values * 255, 0, 255).astype(np.uint8)

    return normalized
