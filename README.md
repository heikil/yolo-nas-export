# YOLO-NAS to ONNX Exporter for Frigate

Convert YOLO-NAS models to ONNX format for use with Frigate NVR.

## Overview

YOLO-NAS models need to be converted to ONNX format to be compatible with Frigate's object detection system. This process involves downloading a pre-trained model and exporting it using the SuperGradients library.

## Prerequisites

- Python 3.9 or higher
- macOS, Linux, or Windows
- Internet connection for downloading dependencies

## Quick Start

```bash
# 1. Download the YOLO-NAS model
wget https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo_nas_s.pt

# 2. Set up environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install --upgrade pip
pip install super-gradients onnx onnxruntime onnxsim

# 3. Export to ONNX
python export_yolonas_to_onnx.py
```

**Note**: Installation may take several minutes and download ~2GB of dependencies including PyTorch.

## Model Source

The YOLO-NAS-S model should be downloaded from Ultralytics:

- **Direct Download**: https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo_nas_s.pt
- **Documentation**: [Ultralytics YOLO-NAS](https://docs.ultralytics.com/models/yolo-nas/#inference-and-validation-examples)

### Available Model Sizes

- `yolo_nas_s.pt` - Small (fastest, recommended for Frigate)
- `yolo_nas_m.pt` - Medium (balanced)
- `yolo_nas_l.pt` - Large (slowest, most accurate)

## Export Output

The script exports **three ONNX models** (~47MB each):

- `yolo_nas_s_320.onnx` - 320x320 (fastest, multi-camera)
- `yolo_nas_s_416.onnx` - 416x416 (balanced, single camera)
- `yolo_nas_s_640.onnx` - 640x640 (best accuracy, single camera)

### Choosing Model Size

| Size | Performance | Use Case | Hardware |
|------|-------------|----------|----------|
| 320x320 | Fastest | Multiple cameras, limited hardware | Low - most CPUs |
| 416x416 | Balanced | Single camera | Medium - modest CPU/GPU |
| 640x640 | Best accuracy | Single camera, best detection | High - powerful CPU/GPU |

**Recommendation**: Start with **640x640** for single camera if you have decent hardware. Fall back to 416x416 or 320x320 if needed.

### Export Settings

The export uses these optimized settings for Frigate:

- **Input sizes**: 320x320, 416x416, and 640x640
- **Format**: ONNX with NCHW tensor layout
- **Output format**: FLAT_FORMAT (required by Frigate - single output tensor)
- **Pixel format**: BGR (OpenCV compatible)
- **Opset version**: 11
- **Batch size**: 1

**Critical**: YOLO-NAS models must be exported with `DetectionOutputFormatMode.FLAT_FORMAT` to work with Frigate. The script automatically includes this.

## Frigate Configuration

### Step 1: Copy Model to Frigate

Copy the ONNX file to your Frigate configuration directory:

```bash
# For single camera - use 640x640
cp yolo_nas_s_640.onnx /path/to/frigate/config/

# For multi-camera - use 320x320
cp yolo_nas_s_320.onnx /path/to/frigate/config/

# For balanced performance - use 416x416
cp yolo_nas_s_416.onnx /path/to/frigate/config/
```

### Step 2: Configure Frigate

Add this to your `config.yml` (choose the configuration matching your model):

#### 640x640 (Best Accuracy - Recommended for Single Camera)

```yaml
detectors:
  onnx:
    type: onnx

model:
  model_type: yolonas
  width: 640
  height: 640
  input_pixel_format: bgr
  input_tensor: nchw
  path: /config/yolo_nas_s_640.onnx
  labelmap_path: /labelmap/coco-80.txt
```

#### 416x416 (Balanced)

```yaml
detectors:
  onnx:
    type: onnx

model:
  model_type: yolonas
  width: 416
  height: 416
  input_pixel_format: bgr
  input_tensor: nchw
  path: /config/yolo_nas_s_416.onnx
  labelmap_path: /labelmap/coco-80.txt
```

#### 320x320 (Fastest - Multi-Camera)

```yaml
detectors:
  onnx:
    type: onnx

model:
  model_type: yolonas
  width: 320
  height: 320
  input_pixel_format: bgr
  input_tensor: nchw
  path: /config/yolo_nas_s_320.onnx
  labelmap_path: /labelmap/coco-80.txt
```

### Hardware Acceleration (Optional)

For better performance, use hardware acceleration:

#### Intel CPU/GPU (OpenVINO)

```yaml
detectors:
  ov:
    type: openvino
    device: GPU  # or CPU

model:
  model_type: yolonas
  width: 640  # Match your model size
  height: 640
  input_pixel_format: bgr
  input_tensor: nchw
  path: /config/yolo_nas_s_640.onnx
  labelmap_path: /labelmap/coco-80.txt
```

The default Frigate image will automatically use OpenVINO when available.

#### AMD GPU (ROCm)

Use the `-rocm` Frigate image:
```bash
ghcr.io/blakeblackshear/frigate:stable-rocm
```

#### NVIDIA GPU (TensorRT)

Use the `-tensorrt` Frigate image:
```bash
ghcr.io/blakeblackshear/frigate:stable-tensorrt
```

For Jetson devices:
```bash
ghcr.io/blakeblackshear/frigate:stable-tensorrt-jp6
```

### Step 3: Verify

1. Restart Frigate
2. Check logs for successful model loading
3. Verify object detection on camera feeds

## Troubleshooting

### PyTorch Version Issues

If you encounter errors with PyTorch 2.6+, the script includes a workaround that sets `weights_only=False` when loading the checkpoint. This is safe for trusted model files.

### Model Export Errors

If you see errors like **"YoloNAS models must be exported in flat format"** or **"Found 4 outputs"** when loading in Frigate:
- This means you're using an older export that doesn't have FLAT_FORMAT
- Re-run the export script - it now includes `output_predictions_format=DetectionOutputFormatMode.FLAT_FORMAT`
- The correct export produces models with only 1 output tensor

### Performance Issues

- **Single camera with modern hardware**: Use 640x640 for best accuracy
- **Single camera with older hardware**: Try 416x416 first, fall back to 320x320
- **Multiple cameras**: Use 320x320 for best performance
- **CPU-only systems**: Use OpenVINO detector type for better performance
- **High inference times**: If >100ms consistently, use a smaller model size

### Choosing Between Sizes

If unsure:
1. Start with **640x640** for single camera with modern hardware
2. Monitor Frigate's CPU/GPU usage and inference times
3. If too slow, drop to 416x416
4. If still slow, use 320x320

## Model Information

- **Training Dataset**: COCO (80 object classes)
- **Input**: RGB images (320x320, 416x416, or 640x640)
- **Output**: Object detections with bounding boxes and class probabilities
- **Classes**: person, bicycle, car, motorcycle, airplane, bus, train, truck, boat, traffic light, fire hydrant, stop sign, parking meter, bench, bird, cat, dog, horse, sheep, cow, elephant, bear, zebra, giraffe, backpack, umbrella, handbag, tie, suitcase, frisbee, skis, snowboard, sports ball, kite, baseball bat, baseball glove, skateboard, surfboard, tennis racket, bottle, wine glass, cup, fork, knife, spoon, bowl, banana, apple, sandwich, orange, broccoli, carrot, hot dog, pizza, donut, cake, chair, couch, potted plant, bed, dining table, toilet, tv, laptop, mouse, remote, keyboard, cell phone, microwave, oven, toaster, sink, refrigerator, book, clock, vase, scissors, teddy bear, hair drier, toothbrush

## Customizing Export Sizes

To export different sizes, modify the `sizes` list in `export_yolonas_to_onnx.py`:

```python
# Edit this line
sizes = [320, 416, 640]  # Add or remove sizes
# Example: sizes = [512, 640, 800]
```

Common sizes: 320, 416, 512, 640, 800, 1024

**Note**: Larger sizes = better accuracy but slower inference.

## License Warning

⚠️ **Important**: The pre-trained YOLO-NAS weights from DeciAI are subject to their license and **cannot be used commercially** without permission.

For commercial use:
1. Contact DeciAI for licensing
2. Train your own model
3. Use a different model architecture

See: https://docs.deci.ai/super-gradients/latest/LICENSE.YOLONAS.html

## References

- [Frigate Documentation](https://docs.frigate.video/)
- [Frigate Object Detectors](https://docs.frigate.video/configuration/object_detectors)
- [Ultralytics YOLO-NAS](https://docs.ultralytics.com/models/yolo-nas/)
- [SuperGradients](https://github.com/Deci-AI/super-gradients)
- [YOLO-NAS Paper](https://github.com/Deci-AI/super-gradients/blob/master/YOLONAS.md)

## Quick Reference

```bash
# Full setup from scratch
python3 -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install --upgrade pip
pip install super-gradients onnx onnxruntime onnxsim

# Download model
wget https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo_nas_s.pt

# Export to ONNX
python export_yolonas_to_onnx.py

# Deactivate when done
deactivate
```
