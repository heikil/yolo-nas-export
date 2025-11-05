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
2. Export it to ONNX format in **three different input sizes**:
   - **320x320** - Fastest, best for multi-camera setups or lower-end hardware
   - **416x416** - Balanced performance and accuracy (good for single camera)
   - **640x640** - Best accuracy, requires more computational resources
3. Create three ONNX files (~47MB each):
   - `yolo_nas_s_320.onnx`
   - `yolo_nas_s_416.onnx`
   - `yolo_nas_s_640.onnx`

### Choosing the Right Size

| Size | Performance | Use Case | Hardware Requirements |
|------|-------------|----------|----------------------|
| 320x320 | Fastest | Multiple cameras, limited hardware | Low - works on most CPUs |
| 416x416 | Balanced | Single camera, good balance | Medium - modest CPU/GPU |
| 640x640 | Best accuracy | Single camera, best detection | High - powerful CPU or GPU recommended |

**Recommendation for single camera**: Start with **640x640** if you have decent hardware (modern CPU or any GPU). Fall back to 416x416 if performance is an issue.

### Export Settings

The export uses these optimized settings for Frigate:

- **Input sizes**: 320x320, 416x416, and 640x640
- **Format**: ONNX with NCHW tensor layout
- **Output format**: FLAT_FORMAT (required by Frigate - single output tensor)
- **Pixel format**: BGR (OpenCV compatible)
- **Opset version**: 11
- **Batch size**: 1

**Important**: YOLO-NAS models must be exported with `DetectionOutputFormatMode.FLAT_FORMAT` to work with Frigate. The export script automatically includes this critical setting.

## Step 5: Deploy to Frigate

### Copy the Model

Copy the ONNX file(s) to your Frigate configuration directory. Choose the size that best fits your needs:

```bash
# Example for Docker setup - copy the 640x640 model for single camera
cp yolo_nas_s_640.onnx /path/to/frigate/config/

# Or copy the 320x320 model for multi-camera setups
cp yolo_nas_s_320.onnx /path/to/frigate/config/

# Or copy the 416x416 model for balanced performance
cp yolo_nas_s_416.onnx /path/to/frigate/config/
```

### Configure Frigate

Add this configuration to your `config.yml`. **Choose the configuration that matches your copied model**:

#### For 640x640 (Best Accuracy - Recommended for Single Camera)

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

#### For 416x416 (Balanced)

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

#### For 320x320 (Fastest - Multi-Camera)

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

For better performance, use hardware acceleration. The configuration is the same, just change the detector type:

#### Intel CPU/GPU (OpenVINO)
```yaml
detectors:
  ov:
    type: openvino
    device: GPU  # or CPU

model:
  model_type: yolonas
  width: 640  # Match your chosen model size
  height: 640
  input_pixel_format: bgr
  input_tensor: nchw
  path: /config/yolo_nas_s_640.onnx  # Use your chosen model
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

Each ONNX file is ~47MB regardless of input size. The input size affects processing time and accuracy, not file size. All models will be cached by Frigate after first load.

### Performance Issues

- **For single camera with modern hardware**: Use the 640x640 model for best accuracy
- **For single camera with older hardware**: Try 416x416 first, fall back to 320x320 if needed
- **For multiple cameras**: Use 320x320 for best performance
- **CPU-only systems**: Consider using OpenVINO detector type for better performance
- **Multiple detectors**: Can be configured if you have sufficient GPU resources

### Model Export Errors

If you see errors like "YoloNAS models must be exported in flat format" or "Found 4 outputs" when loading in Frigate:
- This means you're using an older export that doesn't have FLAT_FORMAT
- Re-run the export script - it now includes `output_predictions_format=DetectionOutputFormatMode.FLAT_FORMAT`
- The correct export should produce models with only 1 output tensor

### Choosing Between Sizes

If unsure which size to use:
1. Start with **640x640** if you have a single camera and modern hardware
2. Monitor Frigate's CPU/GPU usage and inference times
3. If inference is too slow (>100ms consistently), drop down to 416x416
4. If still too slow, use 320x320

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

The export script automatically generates three sizes (320, 416, 640). To customize or add different sizes, modify the `sizes` list in `export_yolonas_to_onnx.py`:

```python
# Edit this line in the script
sizes = [320, 416, 640]  # Add or remove sizes as needed
# Example: sizes = [512, 640, 800]
```

Common sizes used in object detection:
- 320, 416, 512, 640, 800, 1024

Then update your Frigate config to match the size you choose:

```yaml
model:
  width: 640  # Match your exported model size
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
