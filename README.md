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
- Output: `yolo_nas_s.onnx` (ONNX format, ~47MB)

## Frigate Configuration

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

## License

⚠️ **Important**: YOLO-NAS pretrained weights cannot be used commercially without permission from DeciAI.

See: https://docs.deci.ai/super-gradients/latest/LICENSE.YOLONAS.html

## Documentation

For detailed instructions, see [yolo-howto.md](yolo-howto.md)
