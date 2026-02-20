# PyTorch to ONNX Converter

Converts PyTorch models to TensorRT-compatible ONNX format, avoiding common export bugs.

## Installation

```bash
# (Optional) Install torch separately (CPU-only example) to prevent CUDA downloads
pip install --index-url https://download.pytorch.org/whl/cpu torch

pip install -e .
```

## Usage

```bash
# Basic export
python pytorch_to_onnx.py -i model.pt -o model.onnx

# With TensorRT validation
python pytorch_to_onnx.py -i model.pt -o model.onnx --validate-trt --trt-fp16

# See all options
python pytorch_to_onnx.py --help

# Print ONNX metadata (IR, opset, producer, inputs/outputs)
python print_onnx_metadata.py path/to/model.onnx

# JSON output
python print_onnx_metadata.py path/to/model.onnx --json
```

Optional:
- TensorRT (for `--validate-trt`)
- GPU (for TensorRT validation)
