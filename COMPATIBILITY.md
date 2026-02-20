# Compatibility

To be able to run the vision models on the Booster T1, we need to ensure that the software dependencies are compatible with the hardware and operating system.
The Booster T1 comes with an Nvidia Jetson AGX Orin, which runs Jetpack 6.2. 

The Jetpack environment used on Jetson devices comes with a specific set of software versions, and it is important to use compatible versions of libraries and frameworks to ensure that everything works correctly.

Jetpack 6.2 comes with the following software stack[0](https://developer.nvidia.com/embedded/jetpack-sdk-62):
- Ubuntu 22.04
- CUDA 12.6
- TensorRT 10.3
- Python 3.10

Due to this there are also some limitations:
- Python libraries that require CUDA support must be compatible with CUDA 12.6.
- Some libraries, such as onnxruntime-gpu, do not have official builds for the Jetson platform.
  - However, Nvidia provides a custom PyPI index for Jetson-compatible Python packages, which includes some GPU-accelerated libraries, at https://pypi.jetson-ai-lab.io/jp6/cu126.
- Due to incompatibilities (with onnxruntime-gpu + driver) some of the newer models capabilities cannot be used.
  - Specifically this means that .onnx files need to be restricted. The following versions are compatible:
    - IR version 8
    - Opset version 17
  - The current working model (`3rdparty/booster/detection/booster_demo_detection.onnx`) uses exactly this combination.
  - Additionally some features of .onnx files can cause issues:
    - Dynamic input shapes (e.g. batch size) can cause issues with TensorRT.
    - Constant folding and optimization can sometimes cause issues with TensorRT, so it may be necessary to disable these optimizations when exporting models to ONNX format.

These limitations have been taken into account in the conversion tool in [pytorch_to_onnx.py](tools/pytorch_to_onnx/pytorch_to_onnx.py) to ensure that the exported ONNX models are compatible with the Jetson platform.

## Exporter note

The converter intentionally uses the legacy PyTorch ONNX exporter (`dynamo=False`).
In our tests, using the default Dynamo exporter path required `onnxscript` and produced models with newer metadata (e.g. IR 10 / opset 18), which does not match the currently verified Jetson-compatible target (IR 8 / opset 17).
