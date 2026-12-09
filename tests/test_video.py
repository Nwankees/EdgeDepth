"""Video pipeline tests use a fake estimator so no model is downloaded."""

import cv2
import numpy as np

from src.edgedepth.video import process_video, render_frame


class FakeEstimator:
    def __init__(self):
        self.calls = 0

    def predict(self, image_rgb):
        self.calls += 1
        height, width = image_rgb.shape[:2]
        return np.linspace(1, 2, height * width).reshape(height, width)


def test_render_frame_keeps_original_height():
    frame = np.zeros((12, 16, 3), dtype=np.uint8)
    depth = np.ones((6, 8), dtype=np.float32)

    output = render_frame(frame, depth)

    assert output.shape == (12, 32, 3)


def test_process_video_reuses_estimator(tmp_path):
    input_path = tmp_path / "input.avi"
    output_path = tmp_path / "output.mp4"

    writer = cv2.VideoWriter(
        str(input_path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        10,
        (32, 24),
    )
    assert writer.isOpened()

    for _ in range(3):
        writer.write(np.zeros((24, 32, 3), dtype=np.uint8))
    writer.release()

    estimator = FakeEstimator()
    metrics = process_video(input_path, output_path, estimator, max_frames=2)

    assert metrics["frames"] == 2
    assert estimator.calls == 2
    assert output_path.exists()
