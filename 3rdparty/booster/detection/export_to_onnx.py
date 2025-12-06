# /// script
# dependencies = [
#     "torch",
#     "ultralytics",
#     "numpy",
#     "onnxscript",
# ]
# [tool.uv.sources]
# torch = [
#   { index = "pytorch-cpu" },
# ]
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///

import torch
import torch.nn as nn
from pathlib import Path

script_dir = Path(__file__).resolve().parent

# Load your YOLO model
model_input_path = script_dir / "det.pt"
print(f"Loading model from {model_input_path}")
# Load on CPU to avoid GPU dependencies
model = torch.load(model_input_path, map_location="cpu", weights_only=False)['model']
# model.float()  # Ensure model is in float32
model.eval()  # Set to evaluation mode

model_device = next(model.parameters()).device
print(f"Model loaded successfully, running on {model_device}")

# Wrapper to return only predictions
# Needed because YOLO model returns a tuple (predictions, some_other_info)
class YOLOExportWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        preds, _ = self.model(x)  # unpack tuple
        return preds              # only return predictions

# Wrap the model
wrapped_model = YOLOExportWrapper(model)

# Dummy input
imgsz = model.args.imgsz
model_dtype = next(model.parameters()).dtype
print("Model dtype:", model_dtype)
dummy_input = torch.randn(1, 3, imgsz, imgsz, dtype=model_dtype)
print(f"Using dummy input of shape: {dummy_input.shape}")

# Do a forward pass to ensure everything is set up correctly
with torch.no_grad():
    outputs = wrapped_model(dummy_input)
print(f"Forward pass successful, output shape: {outputs.shape}")

# # Export to dynamic batch size ONNX
# dynamic_model_name = model_input_path.stem + "_dynamic.onnx"
# model_output_path_dynamic = script_dir / dynamic_model_name

# print("Exporting dynamic batch size model to ONNX format...")
# torch.onnx.export(
#     wrapped_model,
#     (dummy_input,),
#     model_output_path_dynamic,
#     export_params=True,
#     do_constant_folding=True,
#     input_names=['images'],
#     output_names=['predictions'],
#     dynamic_axes={
#         'images': {0: 'batch_size'}, 
#         'predictions': {0: 'batch_size'}
#     },
#     external_data=False
# )
# print(f"✅ YOLO model exported successfully to {model_output_path_dynamic.name} (predictions only)")

# static_model_name = model_input_path.stem + "_static.onnx"
static_model_name = "booster_demo_detection.onnx"
model_output_path_static = script_dir / static_model_name
print("Exporting static batch size model to ONNX format...")
torch.onnx.export(
    wrapped_model,
    (dummy_input,),
    model_output_path_static,
    export_params=True,
    do_constant_folding=True,
    input_names=['images'],
    output_names=['predictions'],
    external_data=False
)
print(f"✅ YOLO model exported successfully to {model_output_path_static.name} (predictions only)")
