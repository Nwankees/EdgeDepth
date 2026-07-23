"""Video depth estimation with a model loaded only once per run."""

import time

import cv2
import numpy as np

from src.edgedepth.inference import display_map


class DepthEstimator:
    """Reuse the same model across multiple video frames."""

    def __init__(self, model="depth-anything/Depth-Anything-V2-Small-hf"):
        import torch
        from transformers import pipeline

        device = 0 if torch.cuda.is_available() else -1

        self.pipeline = pipeline(
            task="depth-estimation",
            model=model,
            device=device,
        )

    def predict(self, image_rgb):
        from PIL import Image

        prediction = self.pipeline(Image.fromarray(image_rgb))
        return prediction["predicted_depth"].detach().cpu().numpy().astype(
            np.float32
        )


def render_frame(frame_bgr, depth):
    """Place an input frame and its depth visualization side by side."""
    height, width = frame_bgr.shape[:2]

    if depth.shape != (height, width):
        depth = cv2.resize(depth, (width, height))

    heatmap = cv2.applyColorMap(display_map(depth), cv2.COLORMAP_TURBO)
    return np.concatenate([frame_bgr, heatmap], axis=1)


def process_video(input_path, output_path, estimator, max_frames=None):
    """Write a comparison video and return observed processing throughput."""
    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise ValueError(f"Could not open video: {input_path}")

    frame_rate = capture.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(frame_rate) or frame_rate <= 0:
        frame_rate = 30.0

    writer = None
    frames_processed = 0
    start = time.perf_counter()

    try:
        while max_frames is None or frames_processed < max_frames:
            success, frame = capture.read()
            if not success:
                break

            if writer is None:
                height, width = frame.shape[:2]
                codec = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(
                    str(output_path),
                    codec,
                    frame_rate,
                    (2 * width, height),
                )

                if not writer.isOpened():
                    raise RuntimeError(f"Could not write video: {output_path}")

            image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            depth = estimator.predict(image_rgb)

            writer.write(render_frame(frame, depth))
            frames_processed += 1
    finally:
        capture.release()
        if writer is not None:
            writer.release()

    if frames_processed == 0:
        raise ValueError("The input video contained no readable frames.")

    elapsed = time.perf_counter() - start
    return {
        "frames": frames_processed,
        "seconds": elapsed,
        "processing_fps": frames_processed / max(elapsed, 1e-9),
    }
