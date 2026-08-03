# Pretrained model inference validation

## Real-photograph smoke test

A GitHub Actions CPU job on December 9, 2026 loaded
`depth-anything/Depth-Anything-V2-Small-hf` and processed the
512 × 512 real `scikit-image astronaut` photograph.

| Quantity | Measured |
| --- | ---: |
| Image size | 512 × 512 |
| Finite predicted pixels | 262,144 / 262,144 |
| End-to-end time including model loading | 5.91 seconds |
| Minimum raw prediction | -0.1747 |
| Maximum raw prediction | 8.2360 |

**Important:** this 5.91-second value includes model initialization on a GitHub Actions CPU runner and is **not** steady-state inference latency, GPU FPS, or mobile-device performance.

The model's raw predictions are not calibrated metric Z depth. Nonpositive samples are excluded during point-cloud backprojection; see `run.py`.

To reproduce:

```bash
python -m benchmarks.smoke_inference
```

## Video benchmark

The second smoke test uses four frames derived from a real photograph and checks that the depth video pipeline exports all frames. It also reports complete processing throughput with model reuse; see `benchmarks/real_video_smoke.py`.

The real video benchmark **passed on December 9, 2026**, after fixing the workflow's missing OpenCV dependency.

| Quantity | Measured |
| --- | ---: |
| Input resolution | 256 × 256 |
| Frames processed | 4 |
| Output frames verified | 4 |
| Total processing time | 4.342 seconds |
| End-to-end throughput | **0.921 FPS** |
| Runtime | GitHub Actions CPU |

The measurement includes disk decoding, pretrained depth inference, visualization and video encoding. It does not represent isolated model latency, a live camera application's latency, or GPU throughput.

This benchmark is not a measurement of live camera responsiveness, since the frames come from a disk video and output is encoded to disk.

## Remaining work

- Report cold-start and warm steady-state model inference separately.
- Benchmark CUDA on an actual RTX GPU and compare with CPU.
- Evaluate against matched ground-truth metric depth with a documented convention.
- Validate ONNX/Core ML or another deployment runtime before claiming edge deployment.
