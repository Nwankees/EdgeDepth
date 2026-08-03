# Depth estimation notes

## Relative versus metric depth

A monocular neural model can predict a useful scene-depth ordering without knowing the true distance to an object. Some models predict inverse-depth-like quantities rather than metric Z coordinates. Always verify the particular model's output convention before comparing it to a metric sensor or reconstructing 3D.

The visualization normalizes each image for display. It must never be treated as calibrated depth.

## Backprojection

Under a pinhole camera with intrinsics `fx, fy, cx, cy`, pixel `(u, v)` and camera-Z depth `z` map to:

`X = (u - cx) z / fx`

`Y = (v - cy) z / fy`

`Z = z`

If `z` is relative or uses an incorrect convention, the resulting point cloud is not metric.

## Accuracy metrics

- **AbsRel:** mean absolute error divided by valid ground-truth depth.
- **RMSE:** root mean squared error over valid pixels.
- **delta1:** proportion of valid predictions within a max predicted-to-true depth ratio of 1.25.

The evaluator can align a prediction's global scale by matching median depths. This compensates for global scale ambiguity, not spatially varying distortions or a mistaken inverse-depth convention.

## Runtime measurement

The video implementation loads the model once and reuses it across frames. Reported processing FPS includes reading, inference, rendering, and writing the video. GPU execution can be asynchronous; accurate model-only latency benchmarks require explicit synchronization.

A measured processing throughput is not the same as a responsive live camera application. Live applications must also address input capture, memory use, scheduling, frame dropping, and latency jitter.

## Deployment path

The desktop PyTorch pipeline should first be tested against a fixed image/video sample. Then benchmark FP32/FP16 performance, export a verified portable model, and compare outputs with the PyTorch baseline. A mobile runtime requires separate conversion, integration, and device measurements.
