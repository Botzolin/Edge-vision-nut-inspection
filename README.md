# Visual Nut Inspection with Raspberry Pi and Hailo-8

This project checks whether a bolt has exactly four nuts. A camera captures the bolt, an object detection model locates each visible nut, and a live OpenCV window shows the bounding boxes, count, and inspection result.

| Detected nuts | Result |
| --- | --- |
| Exactly 4 | `PASS` |
| Any other count | `FAIL` |

## Hardware and software

- Raspberry Pi 5 (4 GB) with a Raspberry Pi AI HAT+ (Hailo-8).
- Raspberry Pi Camera Module 3 NoIR, a monitor, controlled lighting, and a black foam background.
- Edge Impulse for labeling and training, and Hailo Dataflow Compiler 3.34.0 in WSL for model compilation.
- Python, Picamera2, OpenCV, NumPy, and HailoRT for the live application.

## Implementation

### 1. Capture and label images

I captured images of bolts with different numbers and arrangements of nuts. In Edge Impulse, I drew one bounding box around each visible nut and used a single class, `nut`. Images without nuts had empty annotations.

The exported dataset contains separate `training` and `testing` folders. The `bounding_boxes.labels` files store the box coordinates and dimensions for each image.

### 2. Train and test the model

I trained a YOLO-Pro Nano detector in Edge Impulse with a **640 x 640 RGB** input. Images were resized with their aspect ratio preserved and padded to fit the input. I reviewed the detector's predictions in **Model testing** before exporting it.

### 3. Convert ONNX to HEF

I exported the trained model from Edge Impulse as a TensorFlow SavedModel and converted it to ONNX. The ONNX model exposes six outputs for box and score data. The Python application decodes them after inference.

Hailo Dataflow Compiler parses the ONNX model, quantizes it to INT8 using 64 preprocessed training images, and compiles it into `nuts_heads_clean.hef`. To repeat this step in WSL, run the commands below from the folder containing the ONNX model and the training NPY file.

```bash
python - <<'PY'
import numpy as np

images = np.load("ei-clasificare_obiecte-image-X_training.8.npy", mmap_mode="r")
np.save("nuts_calib.npy", images.reshape(64, 640, 640, 3))
PY

hailo parser onnx nuts_heads_clean.onnx --hw-arch hailo8
hailo optimize nuts_heads_clean.har --hw-arch hailo8 \
  --calib-set-path nuts_calib.npy \
  --output-har-path nuts_optimized.har
hailo compiler nuts_optimized.har --hw-arch hailo8
```

### 4. Run live detection on the Raspberry Pi

The Python script captures **640 x 360** frames, pads them to **640 x 640**, and scales pixel values to `[0, 1]`. Hailo-8 runs inference. The script decodes the outputs, filters boxes by confidence, and uses non-maximum suppression (NMS) to remove duplicate detections. The remaining boxes determine the count and verdict.

I used a confidence threshold of **`0.10`** for the tested setup. The light and black foam background helped keep the edges between adjacent nuts visible.

## Run the application

Place `detection.py` and `nuts_heads_clean.hef` in the same folder on the Pi. Use a Python environment with Picamera2, OpenCV, NumPy, and the `hailo_platform` module available. Run this from a terminal on the Pi desktop to see the OpenCV window.

```bash
cd ~/project_path
python3 detection.py
```

Press `q` to close the window. To test the compiled model separately, run `hailortcli run nuts_heads_clean.hef`. To list the model inputs and outputs, run `hailortcli parse-hef nuts_heads_clean.hef`.

## Results and limitations

In manual tests with the light and background fixed, the system counted **one to five nuts**, including nuts that touched, were spaced apart, or were grouped in pairs. In early tests, the model occasionally missed a fifth nut and briefly showed `PASS`. Adjusting the light and background made the count more consistent.

The compiled model reached **115.46 FPS** in the HailoRT benchmark. This figure covers the model benchmark. The frame rate of the full application, including camera capture and display, was not measured.

## Project files

| File | Purpose |
| --- | --- |
| `detection.py` | Live camera inference, counting, and display |
| `nuts_heads_clean.hef` | Compiled model for Hailo-8 |
| `nuts_heads_clean.onnx` | Model used as input to the Hailo compiler |
| `ei-clasificare_obiecte-image-X_training.8.npy` | Training images used for INT8 calibration |
| `clasificare_obiecte-export.zip` | Dataset archive with original images and bounding boxes |
| TensorFlow SavedModel archive | Original trained model used for ONNX conversion |

## Demo

| PASS: exactly 4 nuts | FAIL: incorrect nut count |
| --- | --- |
| ![PASS example](ex_pass.png) | ![FAIL example](ex_fail.png) |
