#!/usr/bin/env python3
"""
Export YOLO-NAS model to ONNX format for Frigate
Based on Frigate's recommended export settings
"""

import torch
from super_gradients.training import models
from super_gradients.conversion.conversion_enums import DetectionOutputFormatMode

# Monkey patch torch.load to handle the checkpoint file
# This is safe since we trust the yolo_nas_s.pt file
_original_load = torch.load

def patched_load(*args, **kwargs):
    if 'weights_only' not in kwargs:
        kwargs['weights_only'] = False
    return _original_load(*args, **kwargs)

torch.load = patched_load

def load_model():
    """Load the YOLO-NAS model from checkpoint."""
    print("Loading YOLO-NAS model from yolo_nas_s.pt...")
    
    try:
        model = torch.load("yolo_nas_s.pt", map_location='cpu')
        print(f"Loaded model type: {type(model)}")
        
        if isinstance(model, torch.nn.Module):
            print("Model loaded directly from checkpoint")
        else:
            print("Loading with super-gradients...")
            model = models.get("yolo_nas_s", num_classes=80, checkpoint_path="yolo_nas_s.pt")
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Trying to load pretrained YOLO-NAS-S model without custom checkpoint...")
        model = models.get("yolo_nas_s", pretrained_weights="coco")
    
    model.eval()
    return model

def export_model_size(model, img_size):
    """Export model to ONNX for a specific input size."""
    output_file = f"yolo_nas_s_{img_size}.onnx"
    
    print(f"\n{'='*60}")
    print(f"Exporting to ONNX format (input size: {img_size}x{img_size})...")
    print(f"{'='*60}")
    
    # Export to ONNX with FLAT_FORMAT - CRITICAL for Frigate compatibility
    model.export(
        output=output_file,
        engine="onnxruntime",
        input_image_shape=(img_size, img_size),
        output_predictions_format=DetectionOutputFormatMode.FLAT_FORMAT,  # Critical for Frigate
        onnx_simplify=True,
        onnx_export_kwargs={
            "opset_version": 11,
            "do_constant_folding": True,
            "input_names": ["images"],
            "output_names": ["output"],
        }
    )
    
    print(f"✓ Successfully exported to {output_file}")
    return output_file

def export_yolonas_to_onnx():
    """Export YOLO-NAS model to multiple ONNX formats."""
    # Load model once
    model = load_model()
    
    # Export multiple sizes
    # 320: Fastest, lowest accuracy (Frigate recommended for multi-camera)
    # 416: Balanced performance and accuracy
    # 640: Best accuracy, higher computational cost
    sizes = [320, 416, 640]
    
    print("\n" + "="*60)
    print("YOLO-NAS ONNX Export")
    print("="*60)
    print(f"Exporting {len(sizes)} different input sizes: {sizes}")
    print("="*60)
    
    exported_files = []
    for size in sizes:
        try:
            output_file = export_model_size(model, size)
            exported_files.append((size, output_file))
        except Exception as e:
            print(f"✗ Failed to export {size}x{size}: {e}")
    
    # Print summary
    print("\n" + "="*60)
    print("EXPORT SUMMARY")
    print("="*60)
    
    for size, filename in exported_files:
        import os
        file_size_mb = os.path.getsize(filename) / (1024 * 1024)
        print(f"\n{filename}:")
        print(f"  - Input size: {size}x{size}")
        print(f"  - File size: {file_size_mb:.1f} MB")
        print(f"  - Use case: ", end="")
        if size == 320:
            print("Multi-camera setups, lower-end hardware")
        elif size == 416:
            print("Single camera, balanced performance")
        elif size == 640:
            print("Best accuracy, requires good hardware")
    
    # Print Frigate configuration examples
    print("\n" + "="*60)
    print("FRIGATE CONFIGURATION EXAMPLES")
    print("="*60)
    
    for size, filename in exported_files:
        print(f"\n# For {size}x{size} model:")
        print(f"""detectors:
  onnx:
    type: onnx
model:
  model_type: yolonas
  width: {size}
  height: {size}
  input_pixel_format: bgr
  input_tensor: nchw
  path: /config/{filename}
  labelmap_path: /labelmap/coco-80.txt
""")

if __name__ == "__main__":
    export_yolonas_to_onnx()
