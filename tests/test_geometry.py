"""Small sanity checks for projection and visualization."""

import numpy as np

from src.edgedepth.geometry import backproject
from src.edgedepth.inference import display_map


def test_camera_backprojection():
    depth = np.array(
        [
            [0.0, 2.0, 0.0],
            [2.0, 3.0, np.nan],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    colors = np.zeros((3, 3, 3), dtype=np.uint8)

    points, selected_colors = backproject(
        depth,
        colors,
        fx=10,
        fy=10,
        cx=1,
        cy=1,
        stride=1,
    )

    assert points.shape == (4, 3)
    assert selected_colors.shape == (4, 3)
    assert np.any(np.all(np.isclose(points, [0, 0, 3]), axis=1))


def test_depth_visualization():
    depth = np.array(
        [
            [1.0, 2.0],
            [np.nan, 3.0],
        ]
    )

    visualization = display_map(depth)

    assert visualization[0, 0] == 0
    assert visualization[1, 1] == 255
