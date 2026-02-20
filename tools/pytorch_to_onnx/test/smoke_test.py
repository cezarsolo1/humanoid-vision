#!/usr/bin/env python3
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn

from pytorch_to_onnx import convert, TARGET_OPSET_VERSION
from print_onnx_metadata import read_metadata


class CTinyNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 4, kernel_size=3, stride=1, padding=1)
        self.act = nn.ReLU()

    def forward(self, x):
        return self.act(self.conv(x))


def main() -> None:
    with TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        model_path = tmp_path / "tiny.pt"
        onnx_path = tmp_path / "tiny.onnx"

        model = CTinyNet().eval()
        torch.save(model, model_path)

        ok = convert(
            input_path=model_path,
            output_path=onnx_path,
            input_shape=(1, 3, 32, 32),
            opset_version=TARGET_OPSET_VERSION,
            simplify_model=True,
            verbose=False,
        )

        if not ok:
            raise RuntimeError("converter returned failure")
        if not onnx_path.exists() or onnx_path.stat().st_size <= 0:
            raise RuntimeError("ONNX output missing or empty")

        data = read_metadata(onnx_path)        
        print(f"ONNX metadata: {data}")

        print(f"Smoke test passed: {onnx_path}")


if __name__ == "__main__":
    main()
