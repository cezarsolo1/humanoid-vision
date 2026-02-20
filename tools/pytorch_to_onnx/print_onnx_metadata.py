#!/usr/bin/env python3
"""Print ONNX metadata relevant for compatibility checks."""

import argparse
import json
import sys
from pathlib import Path

import onnx


def read_metadata(path: Path) -> dict:
    model = onnx.load(str(path))
    opset_import = {
        imp.domain or "ai.onnx": imp.version for imp in model.opset_import
    }

    return {
        "path": str(path),
        "ir_version": model.ir_version,
        "opset_import": opset_import,
        "producer_name": model.producer_name,
        "producer_version": model.producer_version,
        "model_version": model.model_version,
        "graph_name": model.graph.name,
        "inputs": [value.name for value in model.graph.input],
        "outputs": [value.name for value in model.graph.output],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Print ONNX model metadata")
    parser.add_argument("model", type=Path, help="Path to .onnx file")
    parser.add_argument("--json", action="store_true", help="Print as JSON")
    args = parser.parse_args()

    if not args.model.exists():
        print(f"ERROR: model not found: {args.model}")
        return 1

    metadata = read_metadata(args.model)

    if args.json:
        print(json.dumps(metadata, indent=2, sort_keys=True))
    else:
        print(f"path: {metadata['path']}")
        print(f"ir_version: {metadata['ir_version']}")
        print(f"ai.onnx_opset: {metadata['opset_import'].get('ai.onnx')}")
        print(f"opset_import: {metadata['opset_import']}")
        print(f"producer_name: {metadata['producer_name']}")
        print(f"producer_version: {metadata['producer_version']}")
        print(f"model_version: {metadata['model_version']}")
        print(f"graph_name: {metadata['graph_name']}")
        print(f"inputs: {metadata['inputs']}")
        print(f"outputs: {metadata['outputs']}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
