# EdgeDepth

Depth estimation experiments for still images and videos using PyTorch and OpenCV.

**Status:** Desktop prototype. No Core ML, ARKit or native mobile application has been implemented yet.

## Install

```bash
python -m pip install -r requirements.txt
python -m pytest -q
```

The default model is `depth-anything/Depth-Anything-V2-Small-hf`. Its weights download on first use. Check the model's license before deployment.

## Single image

```bash
python run.py photo.jpg --output depth.png --save-npy predicted.npy
```

Reuse a saved depth map without running inference:

```bash
python run.py photo.jpg --depth-npy predicted.npy --output depth.png
```

## Video

```bash
python run_video.py clip.mp4 --output depth_comparison.mp4 --max-frames 100
```

The video pipeline initializes the model once, then produces a side-by-side source/depth visualization. Processing FPS is measured as frames processed divided by total processing time. It is **not** a claim of real-time capability.

## Quantitative depth evaluation

With matching predicted and ground-truth arrays saved as `.npy` files:

```bash
python evaluate.py predicted.npy ground_truth.npy --median-align
```

Reports valid pixel count, AbsRel, RMSE and the fraction of predictions within a depth ratio of 1.25. The optional scale alignment is important for comparing relative-depth predictions with ground-truth depth. Make sure the depth convention and resolution agree before interpreting these metrics.

## Point-cloud exploration

```bash
python run.py photo.jpg --depth-npy predicted.npy \
    --ply cloud.ply --fx 700 --fy 700 --cx 320 --cy 240
```

The camera values above are examples. The model produces relative depth, so exported points are **not metric 3D coordinates**.

## Verified and unverified

Small CPU tests cover image normalization, geometric backprojection and video processing using a fake estimator. Real model inference, GPU performance and platform deployment require further verification.

## Next milestones

1. Validate output on real images and video.
2. Add timing breakdowns and depth accuracy benchmarks.
3. Investigate ONNX or Core ML export and platform-specific constraints.
4. Build a mobile UI only when the hardware toolchain can be tested.

## Interview notes

Understand pinhole backprojection, relative versus metric depth, model latency, numerical precision and CPU/GPU memory bottlenecks.
