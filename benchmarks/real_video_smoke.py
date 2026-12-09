"""End-to-end video inference benchmark on frames from a real photograph."""

import json
from pathlib import Path
import tempfile

import cv2
import numpy as np
from skimage.data import astronaut

from src.edgedepth.video import DepthEstimator, process_video


def main():
    original = astronaut()
    image = cv2.cvtColor(original, cv2.COLOR_RGB2BGR)
    image = cv2.resize(image, (256, 256))

    with tempfile.TemporaryDirectory() as directory:
        input_path = Path(directory) / "sample.avi"
        output_path = Path(directory) / "depth.mp4"

        video = cv2.VideoWriter(
            str(input_path),
            cv2.VideoWriter_fourcc(*"MJPG"),
            10.0,
            (256, 256),
        )
        if not video.isOpened():
            raise RuntimeError("Could not create input video.")

        # Shifting a real photograph tests decoding, frame processing and export.
        for shift in (0, 3, 6, 9):
            moved = np.roll(image, shift=shift, axis=1)
            video.write(moved)
        video.release()

        estimator = DepthEstimator()
        metrics = process_video(input_path, output_path, estimator)

        capture = cv2.VideoCapture(str(output_path))
        exported_frames = 0
        while capture.read()[0]:
            exported_frames += 1
        capture.release()

        if metrics["frames"] != 4 or exported_frames != 4:
            raise AssertionError("Video pipeline dropped or failed to export frames.")

        print("EDGEDEPTH_VIDEO=" + json.dumps({
            "frames_processed": metrics["frames"],
            "frames_exported": exported_frames,
            "image_resolution": "256x256",
            "elapsed_seconds": round(metrics["seconds"], 3),
            "processing_fps": round(metrics["processing_fps"], 3),
            "runtime": "GitHub Actions CPU",
            "status": "passed",
        }, sort_keys=True))


if __name__ == "__main__":
    main()
