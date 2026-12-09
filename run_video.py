"""Command-line entry point for video depth estimation."""

import argparse

from src.edgedepth.video import DepthEstimator, process_video


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="Path to a video file")
    parser.add_argument("--output", default="depth_comparison.mp4")
    parser.add_argument("--max-frames", type=int)
    parser.add_argument(
        "--model",
        default="depth-anything/Depth-Anything-V2-Small-hf",
    )
    args = parser.parse_args()

    if args.max_frames is not None and args.max_frames <= 0:
        parser.error("--max-frames must be greater than zero.")

    estimator = DepthEstimator(model=args.model)
    metrics = process_video(
        args.input,
        args.output,
        estimator,
        max_frames=args.max_frames,
    )

    print(f"Processed frames: {metrics['frames']}")
    print(f"Elapsed time: {metrics['seconds']:.2f} seconds")
    print(f"Processing throughput: {metrics['processing_fps']:.2f} fps")
    print("Note: the depth map represents relative, not metric, distance.")


if __name__ == "__main__":
    main()
