# YOLO-NAS to ONNX Exporter for Frigate

Convert YOLO-NAS models to ONNX format for use with Frigate NVR.

## Quick Start

```bash
# 1. Download the YOLO-NAS model
wget https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo_nas_s.pt

# 2. Set up environment
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install super-gradients onnx onnxruntime onnxsim

# 3. Export to ONNX
python export_yolonas_to_onnx.py
```

## Files

- `export_yolonas_to_onnx.py` - Export script
- `yolo-howto.md` - Detailed instructions
- `.gitignore` - Git ignore patterns

## Model Source

The YOLO-NAS-S model should be downloaded from:
https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo_nas_s.pt

See [Ultralytics YOLO-NAS Documentation](https://docs.ultralytics.com/models/yolo-nas/#inference-and-validation-examples)

## Output

- Input: `yolo_nas_s.pt` (pretrained model)
- Output: Three ONNX models (~47MB each):
  - `yolo_nas_s_320.onnx` - 320x320 (fastest, multi-camera)
  - `yolo_nas_s_416.onnx` - 416x416 (balanced, single camera)
  - `yolo_nas_s_640.onnx` - 640x640 (best accuracy, single camera)

## Choosing Model Size

- **Single camera with good hardware**: Use 640x640 for best accuracy
- **Single camera with limited hardware**: Use 416x416 for balanced performance
- **Multiple cameras or low-end hardware**: Use 320x320 for speed

## Frigate Configuration

### For 640x640 (recommended for single camera):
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

### For 320x320 (fastest, multi-camera):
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

See [yolo-howto.md](yolo-howto.md) for 416x416 and hardware acceleration options.

## License

⚠️ **Important**: YOLO-NAS pretrained weights cannot be used commercially without permission from DeciAI.

See: https://docs.deci.ai/super-gradients/latest/LICENSE.YOLONAS.html

## Documentation

For detailed instructions, see [yolo-howto.md](yolo-howto.md)
