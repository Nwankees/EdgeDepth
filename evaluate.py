"""Evaluate saved depth predictions against ground-truth NumPy arrays."""

import argparse

import numpy as np

from src.edgedepth.metrics import evaluate_depth


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prediction", help="Predicted depth .npy file")
    parser.add_argument("ground_truth", help="Metric ground-truth depth .npy file")
    parser.add_argument(
        "--median-align",
        action="store_true",
        help="Correct an unknown global depth scale before evaluation",
    )
    args = parser.parse_args()

    prediction = np.load(args.prediction)
    ground_truth = np.load(args.ground_truth)

    metrics = evaluate_depth(
        prediction,
        ground_truth,
        median_align=args.median_align,
    )

    print(f"Valid pixels: {metrics.valid_pixels}")
    print(f"Prediction scale factor: {metrics.scale:.4f}")
    print(f"Absolute relative error: {metrics.abs_rel:.4f}")
    print(f"Root mean squared error: {metrics.rmse:.4f}")
    print(f"Fraction within delta < 1.25: {metrics.delta_1:.4f}")


if __name__ == "__main__":
    main()
