"""Offline unit tests for depth error metrics."""

import numpy as np
import pytest

from src.edgedepth.metrics import evaluate_depth


def test_identical_depth_has_zero_error():
    ground_truth = np.array([[1.0, 2.0], [3.0, 4.0]])
    metrics = evaluate_depth(ground_truth, ground_truth)

    assert metrics.valid_pixels == 4
    assert metrics.abs_rel == pytest.approx(0.0)
    assert metrics.rmse == pytest.approx(0.0)
    assert metrics.delta_1 == pytest.approx(1.0)


def test_median_alignment_fixes_uniform_scale():
    ground_truth = np.array([[1.0, 2.0], [3.0, 4.0]])
    metrics = evaluate_depth(2 * ground_truth, ground_truth, median_align=True)

    assert metrics.scale == pytest.approx(0.5)
    assert metrics.rmse == pytest.approx(0.0)


def test_invalid_pixels_are_ignored():
    prediction = np.array([[1.0, 2.0], [5.0, 0.0]])
    ground_truth = np.array([[1.0, 2.0], [np.nan, 0.0]])

    assert evaluate_depth(prediction, ground_truth).valid_pixels == 2


def test_mismatched_shapes_are_rejected():
    with pytest.raises(ValueError):
        evaluate_depth(np.ones((2, 3)), np.ones((3, 2)))
