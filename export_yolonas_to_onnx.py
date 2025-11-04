#!/usr/bin/env python3
"""
Export YOLO-NAS model to ONNX format for Frigate
Based on Frigate's recommended export settings
"""

import torch
from super_gradients.training import models

# Monkey patch torch.load to handle the checkpoint file
# This is safe since we trust the yolo_nas_s.pt file
_original_load = torch.load

def patched_load(*args, **kwargs):
    if 'weights_only' not in kwargs:
        kwargs['weights_only'] = False
    return _original_load(*args, **kwargs)

torch.load = patched_load

def export_yolonas_to_onnx():
    print("Loading YOLO-NAS model from yolo_nas_s.pt...")
    
    # The .pt file might be a full model, not just weights
    # Try loading it directly
    try:
        model = torch.load("yolo_nas_s.pt", map_location='cpu')
        print(f"Loaded model type: {type(model)}")
        
        # If it's already a model, just use it
        if isinstance(model, torch.nn.Module):
            print("Model loaded directly from checkpoint")
        else:
            # It's a state dict, load with super-gradients
            print("Loading with super-gradients...")
            model = models.get("yolo_nas_s", num_classes=80, checkpoint_path="yolo_nas_s.pt")
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Trying to load pretrained YOLO-NAS-S model without custom checkpoint...")
        model = models.get("yolo_nas_s", pretrained_weights="coco")
    
    model.eval()
    
    # Export parameters matching Frigate requirements
    # Using 320x320 as recommended by Frigate docs for better performance
    img_size = 320
    batch_size = 1
    
    # Create dummy input
    dummy_input = torch.randn(batch_size, 3, img_size, img_size)
    
    output_file = "yolo_nas_s.onnx"
    
    print(f"Exporting to ONNX format (input size: {img_size}x{img_size})...")
    
    # Export to ONNX
    model.export(
        output=output_file,
        engine="onnxruntime",  # Use onnxruntime engine
        input_image_shape=(img_size, img_size),
        onnx_simplify=True,
        onnx_export_kwargs={
            "opset_version": 11,
            "do_constant_folding": True,
            "input_names": ["images"],
            "output_names": ["output"],
        }
    )
    
    print(f"✓ Successfully exported to {output_file}")
    print(f"\nModel details:")
    print(f"  - Input size: {img_size}x{img_size}")
    print(f"  - Format: ONNX")
    print(f"  - Batch size: {batch_size}")
    print(f"\nFrigate configuration:")
    print(f"""
detectors:
  onnx:
    type: onnx
model:
  model_type: yolonas
  width: {img_size}
  height: {img_size}
  input_pixel_format: bgr
  input_tensor: nchw
  path: /config/yolo_nas_s.onnx
  labelmap_path: /labelmap/coco-80.txt
""")

if __name__ == "__main__":
    export_yolonas_to_onnx()
