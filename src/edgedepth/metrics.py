"""Evaluate depth predictions against ground-truth depth maps."""

from dataclasses import dataclass

import numpy as np


@dataclass
class DepthMetrics:
    valid_pixels: int
    scale: float
    abs_rel: float
    rmse: float
    delta_1: float


def evaluate_depth(prediction, ground_truth, median_align=False, min_depth=1e-3):
    """Compute AbsRel, RMSE and delta<1.25 over valid positive pixels.

    Median alignment rescales the prediction to match ground-truth median
    depth. It cannot repair inverse-depth or incompatible depth conventions.
    """
    prediction = np.asarray(prediction, dtype=np.float64)
    ground_truth = np.asarray(ground_truth, dtype=np.float64)

    if prediction.shape != ground_truth.shape or prediction.ndim != 2:
        raise ValueError("Prediction and ground truth must be matching HxW arrays.")

    valid = (
        np.isfinite(prediction)
        & np.isfinite(ground_truth)
        & (prediction > min_depth)
        & (ground_truth > min_depth)
    )

    if not np.any(valid):
        raise ValueError("No valid depth pairs are available for evaluation.")

    predicted = prediction[valid]
    target = ground_truth[valid]
    scale = 1.0

    if median_align:
        scale = float(np.median(target) / np.median(predicted))
        predicted = predicted * scale

    abs_rel = np.mean(np.abs(predicted - target) / target)
    rmse = np.sqrt(np.mean((predicted - target) ** 2))

    ratio = np.maximum(predicted / target, target / predicted)
    delta_1 = np.mean(ratio < 1.25)

    return DepthMetrics(
        valid_pixels=int(valid.sum()),
        scale=float(scale),
        abs_rel=float(abs_rel),
        rmse=float(rmse),
        delta_1=float(delta_1),
    )
