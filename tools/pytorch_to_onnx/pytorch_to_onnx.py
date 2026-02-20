#!/usr/bin/env python3
"""
PyTorch to ONNX Converter - Simplified

Converts PyTorch models to TensorRT-compatible ONNX format.
Avoids common export bugs like bias sharing.

Usage:
    python pytorch_to_onnx.py -i model.pt -o model.onnx
    python pytorch_to_onnx.py -i model.pt -o model.onnx --validate-trt --trt-fp16
"""

import argparse
import sys
import subprocess
from pathlib import Path
import warnings

try:
    import torch
    import torch.nn as nn
    import onnx
    import onnxruntime as ort
    from onnxsim import simplify
except ImportError as e:
    print(f"ERROR: Missing dependency: {e}")
    print("Install with: pip install -e .")
    sys.exit(1)


TARGET_IR_VERSION = 8
TARGET_OPSET_VERSION = 17


class YOLOWrapper(nn.Module):
    """Wrapper for models that return tuples."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        result = self.model(x)
        return result[0] if isinstance(result, tuple) else result


def _model_dtype(model: nn.Module) -> torch.dtype:
    """Get model dtype with a safe default for parameterless modules."""
    first_param = next(model.parameters(), None)
    return first_param.dtype if first_param is not None else torch.float32


def _print(message: str, verbose: bool = False) -> None:
    if verbose:
        print(message)


def load_model(path: Path, verbose: bool = False):
    """Load PyTorch model from checkpoint."""
    if not path.exists():
        raise FileNotFoundError(f"Model not found: {path}")

    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    except ModuleNotFoundError as e:
        if "ultralytics" in str(e):
            raise RuntimeError(
                "This checkpoint requires ultralytics. Install dependencies with 'pip install -e .'"
            ) from e
        raise

    if isinstance(checkpoint, dict):
        model = checkpoint.get("model", checkpoint)
        if model is checkpoint and "state_dict" in checkpoint:
            raise ValueError("Checkpoint contains only state_dict, need full model")
    else:
        model = checkpoint

    if not isinstance(model, nn.Module):
        raise TypeError(f"Expected nn.Module, got {type(model).__name__}")

    model.eval()

    if verbose:
        first_param = next(model.parameters(), None)
        if first_param is None:
            _print("  Model loaded: no parameters, using float32 for dummy input", verbose)
        else:
            _print(f"  Model loaded: {first_param.device}, {first_param.dtype}", verbose)

    return model


def wrap_if_needed(model, input_shape, verbose: bool = False):
    """Wrap model if it returns tuples."""
    dummy_input = torch.randn(*input_shape, dtype=_model_dtype(model))

    with torch.no_grad():
        output = model(dummy_input)

    if isinstance(output, tuple):
        _print("  Wrapping model (tuple output detected)", verbose)
        return YOLOWrapper(model)

    return model


def export_onnx(
    model,
    output_path: Path,
    input_shape: tuple,
    input_name: str = "images",
    output_name: str = "predictions",
    opset_version: int = TARGET_OPSET_VERSION,
    constant_folding: bool = False,
    dynamic_batch: bool = False,
    verbose: bool = False,
):
    """Export model to ONNX format."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    _print(f"  Exporting: opset={opset_version}, constant_folding={constant_folding}", verbose)

    dtype = _model_dtype(model)
    dummy_input = torch.randn(*input_shape, dtype=dtype)

    dynamic_axes = {
        input_name: {0: "batch_size"},
        output_name: {0: "batch_size"},
    } if dynamic_batch else None

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning)
        torch.onnx.export(
            model,
            (dummy_input,),
            str(output_path),
            export_params=True,
            opset_version=opset_version,
            do_constant_folding=constant_folding,
            input_names=[input_name],
            output_names=[output_name],
            dynamic_axes=dynamic_axes,
            verbose=verbose,
            keep_initializers_as_inputs=False,
            dynamo=False,
        )


def validate_onnx(
    path: Path,
    expected_ir_version: int | None = None,
    expected_opset_version: int | None = None,
    verbose: bool = False,
):
    """Validate ONNX model."""
    model = onnx.load(str(path))
    onnx.checker.check_model(model)

    opset_import = {
        imp.domain or "ai.onnx": imp.version for imp in model.opset_import
    }

    if expected_ir_version is not None and model.ir_version != expected_ir_version:
        raise RuntimeError(
            f"Unexpected ONNX IR version: got {model.ir_version}, expected {expected_ir_version}"
        )

    if expected_opset_version is not None:
        ai_onnx_opset = opset_import.get("ai.onnx")
        if ai_onnx_opset != expected_opset_version:
            raise RuntimeError(
                f"Unexpected ai.onnx opset version: got {ai_onnx_opset}, expected {expected_opset_version}"
            )

    try:
        ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    except Exception as e:
        raise RuntimeError(f"ONNX Runtime validation failed: {e}")

    if verbose:
        print(f"  ONNX metadata: ir={model.ir_version}, opset={opset_import.get('ai.onnx')}")
        print("  ONNX validation passed")


def simplify_onnx(path: Path, verbose: bool = False):
    """Simplify ONNX model."""
    model = onnx.load(str(path))
    model_simplified, check = simplify(model)
    if not check:
        _print("  Simplification skipped", verbose)
        return False

    onnx.save(model_simplified, str(path))

    data_file = Path(str(path) + ".data")
    if data_file.exists():
        uses_external = any(
            initializer.HasField("data_location")
            and initializer.data_location == onnx.TensorProto.EXTERNAL
            for initializer in model_simplified.graph.initializer
        )
        if not uses_external:
            data_file.unlink()
            _print("  Removed unused external data file", verbose)

    _print("  Model simplified", verbose)
    return True


def _build_trtexec_command(
    trtexec: Path,
    onnx_path: Path,
    temp_engine: Path,
    workspace_gb: int,
    use_fp16: bool,
) -> list[str]:
    cmd = [
        str(trtexec),
        f"--onnx={onnx_path}",
        f"--saveEngine={temp_engine}",
        f"--workspace={workspace_gb * 1024}",
    ]
    if use_fp16:
        cmd.append("--fp16")
    return cmd


def _run_trtexec(cmd: list[str], verbose: bool) -> None:
    process = subprocess.run(
        cmd,
        check=False,
        capture_output=not verbose,
        text=True,
    )

    if process.returncode == 0:
        return

    if verbose:
        raise RuntimeError("trtexec failed")

    stderr = (process.stderr or "").strip()
    stdout = (process.stdout or "").strip()
    details = stderr or stdout or "No output captured"
    raise RuntimeError(f"trtexec failed: {details}")


def validate_tensorrt(
    onnx_path: Path,
    trtexec_path: str = "/usr/src/tensorrt/bin/trtexec",
    use_fp16: bool = False,
    workspace_gb: int = 4,
    verbose: bool = False,
):
    """Validate ONNX by building TensorRT engine."""
    _print("\nTensorRT Validation", verbose)

    trtexec = Path(trtexec_path)
    if not trtexec.exists():
        raise FileNotFoundError(f"trtexec not found: {trtexec_path}")

    temp_engine = onnx_path.with_suffix(".engine.tmp")
    cmd = _build_trtexec_command(trtexec, onnx_path, temp_engine, workspace_gb, use_fp16)

    _print(f"Running: {' '.join(cmd)}", verbose)

    try:
        _run_trtexec(cmd, verbose)
        print("TensorRT validation: PASS")
    finally:
        if temp_engine.exists():
            temp_engine.unlink()


def convert(
    input_path: Path,
    output_path: Path,
    input_shape: tuple,
    input_name: str = "images",
    output_name: str = "predictions",
    opset_version: int = TARGET_OPSET_VERSION,
    constant_folding: bool = False,
    simplify_model: bool = True,
    dynamic_batch: bool = False,
    validate_trt: bool = False,
    trt_fp16: bool = False,
    trt_workspace: int = 4,
    trtexec_path: str = "/usr/src/tensorrt/bin/trtexec",
    verbose: bool = False,
) -> bool:
    """Run full conversion pipeline."""
    _print("PyTorch to ONNX Export\n", verbose)

    try:
        model = load_model(input_path, verbose)
        model = wrap_if_needed(model, input_shape, verbose)

        export_onnx(
            model=model,
            output_path=output_path,
            input_shape=input_shape,
            input_name=input_name,
            output_name=output_name,
            opset_version=opset_version,
            constant_folding=constant_folding,
            dynamic_batch=dynamic_batch,
            verbose=verbose,
        )

        expected_ir_version = TARGET_IR_VERSION if opset_version == TARGET_OPSET_VERSION else None
        validate_onnx(
            output_path,
            expected_ir_version=expected_ir_version,
            expected_opset_version=opset_version,
            verbose=verbose,
        )

        if simplify_model:
            simplify_onnx(output_path, verbose)
            validate_onnx(
                output_path,
                expected_ir_version=expected_ir_version,
                expected_opset_version=opset_version,
                verbose=verbose,
            )

        size_mb = output_path.stat().st_size / (1024 * 1024)
        print(f"Exported: {output_path} ({size_mb:.1f} MB)")

        if validate_trt:
            validate_tensorrt(
                output_path,
                trtexec_path,
                trt_fp16,
                trt_workspace,
                verbose,
            )

        return True

    except Exception as e:
        print(f"ERROR: {e}")
        if verbose:
            import traceback
            traceback.print_exc()
        return False


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert PyTorch models to TensorRT-compatible ONNX",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
examples:
  # Basic export
  %(prog)s -i model.pt -o model.onnx

  # With TensorRT validation (requires GPU)
  %(prog)s -i model.pt -o model.onnx --validate-trt --trt-fp16

  # Custom input shape
  %(prog)s -i model.pt -o model.onnx --input-shape 1 3 224 224

  # Dynamic batch size
  %(prog)s -i model.pt -o model.onnx --dynamic-batch

  # CI/CD mode (no GPU needed)
  %(prog)s -i model.pt -o model.onnx --verbose
""",
    )

    parser.add_argument("-i", "--input", type=Path, required=True, help="Input PyTorch model (.pt file)")
    parser.add_argument("-o", "--output", type=Path, required=True, help="Output ONNX model path")

    parser.add_argument(
        "--input-shape",
        type=int,
        nargs=4,
        default=[1, 3, 640, 640],
        metavar=("B", "C", "H", "W"),
        help="Input shape (default: 1 3 640 640)",
    )
    parser.add_argument("--input-name", default="images", help="ONNX input name (default: images)")
    parser.add_argument("--output-name", default="predictions", help="ONNX output name (default: predictions)")
    parser.add_argument(
        "--opset",
        type=int,
        default=TARGET_OPSET_VERSION,
        help=(
            f"ONNX opset version (default: {TARGET_OPSET_VERSION}). "
            "ONNX Runtime 1.16+ supports upto opset 19"
        ),
    )

    parser.add_argument(
        "--constant-folding",
        action="store_true",
        help=(
            "Enable constant folding during export (NOT RECOMMENDED). "
            "Can create shared bias tensors causing TensorRT failures"
        ),
    )
    parser.add_argument(
        "--no-simplify",
        action="store_true",
        help="Skip ONNX graph simplification. Results in larger models but faster export",
    )
    parser.add_argument(
        "--dynamic-batch",
        action="store_true",
        help="Enable dynamic batch size. Allows variable batch dimension at inference time",
    )

    parser.add_argument(
        "--validate-trt",
        action="store_true",
        help=(
            "Validate ONNX by building TensorRT engine (requires GPU and trtexec). "
            "Ensures full end-to-end compatibility"
        ),
    )
    parser.add_argument(
        "--trt-fp16",
        action="store_true",
        help="Use FP16 precision for TensorRT validation. Tests model compatibility with half-precision inference",
    )
    parser.add_argument("--trt-workspace", type=int, default=4, help="TensorRT workspace GB (default: 4)")
    parser.add_argument("--trtexec-path", default="/usr/src/tensorrt/bin/trtexec", help="Path to trtexec binary")

    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose output")
    return parser


def main() -> None:
    args = _build_parser().parse_args()

    success = convert(
        input_path=args.input,
        output_path=args.output,
        input_shape=tuple(args.input_shape),
        input_name=args.input_name,
        output_name=args.output_name,
        opset_version=args.opset,
        constant_folding=args.constant_folding,
        simplify_model=not args.no_simplify,
        dynamic_batch=args.dynamic_batch,
        validate_trt=args.validate_trt,
        trt_fp16=args.trt_fp16,
        trt_workspace=args.trt_workspace,
        trtexec_path=args.trtexec_path,
        verbose=args.verbose,
    )

    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
