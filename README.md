# Vision

## Raw data

The data is too large to store in git, so use the links below to download it.

- Rosbag with RGB + depth (30GB) 
    - Link 1: [TUe Onedrive](https://tuenl-my.sharepoint.com/:u:/g/personal/a_j_r_guillot_tue_nl/IQBVpXKBPM4vRYWpiI5eRlBHARGppWMQedauHATNRQy44e0?e=tNqfEs)

- Rosbag with Realsense and ZED2 (~14GB)
    - Link 1: [TUe Onedrive](https://tuenl-my.sharepoint.com/:u:/g/personal/a_j_r_guillot_tue_nl/IQA1z7GSrI78TYqP7nVNO7jxAUn7J80RRcJIjiXx5kYIvt8?e=03g4A1)

## Compatibility

The Booster T1 comes with an Nvidia Jetson AGX Orin.
We are running this with Jetpack 6.2, which includes[0](https://developer.nvidia.com/embedded/jetpack-sdk-62):
- Ubuntu 22.04
- CUDA 12.6
- TensorRT 10.3

There is no onnxruntime package that supports TensorRT 10.3.
The options are:
- Build onnxruntime from source, linking against TensorRT 10.3
- Use onnxruntime-gpu with CUDA (but no TensorRT acceleration)
- Skip onnxruntime and use TensorRT directly (via trtexec or custom C++/Python code)

https://copilot.microsoft.com/chats/3to7CUPmDV5Qsdk6okY9D

Test if onnxruntime for Jetpack 6.0 works with Jetpack 6.2.
Link: https://elinux.org/Jetson_Zoo#ONNX_Runtime

For now we can do CUDA-based inference with onnxruntime-gpu (and TensorRT separately if needed).
For CUDA 12.6 we can use onnxruntime-gpu
https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#cuda-12x


Alternative:
Use pytorch + torch-tensorrt as the inference engine.
This is officially supported by Nvidia for Jetson devices.
https://developer.nvidia.com/blog/accelerating-pytorch-inference-on-nvidia-jetson-platforms-with-torch-tensorrt/


## Savior?

Nvidia provides a custom PyPI index for Jetson-compatible Python packages.
This includes onnxruntime-gpu builds!
These probably do NOT support TensorRT, but at least we get CUDA acceleration.

https://pypi.jetson-ai-lab.io/jp6/cu126
