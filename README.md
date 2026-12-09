# EdgeDepth

**Status: desktop Python single-image depth prototype.** This is not yet a mobile app, real-time pipeline, Core ML integration or ARKit system.

## Setup
```bash
python -m pip install -r requirements.txt
python -m pytest -q
python run.py photo.jpg --output depth.png --save-npy predicted.npy
# To reuse saved depth without downloading a model:
python run.py photo.jpg --depth-npy predicted.npy --output depth.png
```
The default inference model is `depth-anything/Depth-Anything-V2-Small-hf`, fetched on initial use through Hugging Face Transformers. Review its model card and license before use.

Optional uncalibrated point-cloud visualization:
```bash
python run.py photo.jpg --depth-npy predicted.npy --ply cloud.ply --fx 700 --fy 700 --cx 320 --cy 240
```
Use actual camera intrinsics rather than the placeholder values. Relative model output does **not** produce metric depth; point coordinates are not calibrated meters.

## Theory
Given pixel `(u,v)`, depth `z`, and intrinsics `fx,fy,cx,cy`, backproject:
`X=(u-cx)z/fx`, `Y=(v-cy)z/fy`, `Z=z`.
The output visualizer min-max normalizes each image for display only; it must not be used as a metric depth comparison.

## Planned
Benchmark timing and depth error, ONNX export, optimized inference, video processing, then optional Core ML and iPhone deployment when suitable hardware is available.

## Verification
Local CPU unit tests covered backprojection and visualization. Pretrained inference and on-device runtime have not been exercised yet.
