# YOLO-NAS to ONNX Export for Frigate

This guide explains how to convert a YOLO-NAS model to ONNX format for use with Frigate NVR.

## Overview

YOLO-NAS models need to be converted to ONNX format to be compatible with Frigate's object detection system. This process involves downloading a pre-trained model and exporting it using the SuperGradients library.

## Prerequisites

- Python 3.9 or higher
- macOS, Linux, or Windows
- Internet connection for downloading dependencies

## Step 1: Download the YOLO-NAS Model

Download the pre-trained YOLO-NAS-S model from Ultralytics:

**Source**: [Ultralytics YOLO-NAS Documentation](https://docs.ultralytics.com/models/yolo-nas/#inference-and-validation-examples)

**Direct Download**:
```bash
wget https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo_nas_s.pt
```

Or manually download from: https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo_nas_s.pt

### Available Model Sizes

- `yolo_nas_s.pt` - Small (fastest, least accurate)
- `yolo_nas_m.pt` - Medium (balanced)
- `yolo_nas_l.pt` - Large (slowest, most accurate)

For Frigate, the small model (`yolo_nas_s.pt`) is recommended for real-time performance.

## Step 2: Set Up Python Environment

Create a virtual environment to isolate dependencies:

```bash
# Create virtual environment
python3 -m venv venv

# Activate virtual environment
# On macOS/Linux:
source venv/bin/activate
# On Windows:
# venv\Scripts\activate

# Upgrade pip
pip install --upgrade pip
```

## Step 3: Install Dependencies

Install the required Python packages:

```bash
pip install super-gradients onnx onnxruntime onnxsim
```

This will install:
- `super-gradients` - DeciAI's training library for YOLO-NAS
- `onnx` - ONNX format tools
- `onnxruntime` - ONNX runtime for inference
- `onnxsim` - ONNX model simplification

**Note**: This process may take several minutes and download ~2GB of dependencies including PyTorch.

## Step 4: Export to ONNX

Run the export script:

```bash
python export_yolonas_to_onnx.py
```

The script will:
1. Load the YOLO-NAS model from `yolo_nas_s.pt`
2. Export it to ONNX format with 320x320 input size
3. Create `yolo_nas_s.onnx` (~47MB)

### Export Settings

The export uses these optimized settings for Frigate:

- **Input size**: 320x320 (recommended by Frigate for efficiency)
- **Format**: ONNX with NCHW tensor layout
- **Pixel format**: BGR (OpenCV compatible)
- **Opset version**: 11
- **Batch size**: 1

## Step 5: Deploy to Frigate

### Copy the Model

Copy `yolo_nas_s.onnx` to your Frigate configuration directory:

```bash
# Example for Docker setup
cp yolo_nas_s.onnx /path/to/frigate/config/
```

### Configure Frigate

Add this configuration to your `config.yml`:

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
  path: /config/yolo_nas_s.onnx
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
  width: 320
  height: 320
  input_pixel_format: bgr
  input_tensor: nchw
  path: /config/yolo_nas_s.onnx
  labelmap_path: /labelmap/coco-80.txt
```

The default Frigate image will automatically use OpenVINO when available.

## Step 6: Verify in Frigate

1. Restart Frigate
2. Check the Frigate logs for successful model loading
3. Verify object detection is working on your camera feeds

## Troubleshooting

### PyTorch Version Issues

If you encounter errors with PyTorch 2.6+, the script includes a workaround that sets `weights_only=False` when loading the checkpoint. This is safe for trusted model files.

### Model Size Concerns

The ONNX file (~47MB) is normal for YOLO-NAS-S. It will be cached by Frigate after first load.

### Performance Issues

- For CPU-only systems, consider using OpenVINO detector type for better performance
- The 320x320 input size is optimized for speed; you can use 640x640 for better accuracy by modifying the script
- Multiple detectors can be configured if you have sufficient GPU resources

## Model Information

- **Training Dataset**: COCO (80 object classes)
- **Input**: 320x320 RGB images
- **Output**: Object detections with bounding boxes and class probabilities
- **Classes**: person, bicycle, car, motorcycle, airplane, bus, train, truck, boat, traffic light, etc. (see COCO dataset for full list)

## License Warning

⚠️ **Important**: The pre-trained YOLO-NAS weights from DeciAI are subject to their license and **cannot be used commercially** without permission.

For commercial use, you must:
1. Contact DeciAI for licensing
2. Train your own model
3. Use a different model architecture

See: https://docs.deci.ai/super-gradients/latest/LICENSE.YOLONAS.html

## Alternative Input Sizes

To export with a different input size, modify the `img_size` variable in `export_yolonas_to_onnx.py`:

```python
img_size = 640  # Change from 320 to 640
```

Then update your Frigate config to match:

```yaml
model:
  width: 640
  height: 640
```

**Note**: Larger input sizes provide better accuracy but require more computational resources and may not achieve real-time performance on all hardware.

## References

- [Frigate Documentation](https://docs.frigate.video/)
- [Frigate Object Detectors](https://docs.frigate.video/configuration/object_detectors)
- [Ultralytics YOLO-NAS](https://docs.ultralytics.com/models/yolo-nas/)
- [SuperGradients](https://github.com/Deci-AI/super-gradients)
- [YOLO-NAS Paper](https://github.com/Deci-AI/super-gradients/blob/master/YOLONAS.md)

## Quick Reference Commands

```bash
# Full setup from scratch
python3 -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows
pip install --upgrade pip
pip install super-gradients onnx onnxruntime onnxsim

# Download model (if not already done)
wget https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo_nas_s.pt

# Export to ONNX
python export_yolonas_to_onnx.py

# Deactivate virtual environment when done
deactivate
```
