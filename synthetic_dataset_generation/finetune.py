#!/usr/bin/env python3
"""
Fine-tune a YOLOv8 model on synthetic + real field images.

Expects data in the following layout (YOLO format):
    data/
        images/train/   -- training images (.png/.jpg)
        images/val/     -- validation images
        labels/train/   -- YOLO label files (.txt)
        labels/val/

Usage:
    python finetune.py --data ./synthetic_data --model yolov8n.pt --epochs 50

Requirements:
    pip install ultralytics
"""

import argparse
import os
import yaml
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune YOLOv8 on synthetic field data")
    parser.add_argument("--data", required=True, help="Path to dataset root (must contain images/ and labels/)")
    parser.add_argument("--model", default="yolov8n.pt", help="Base model weights (e.g. yolov8n.pt, yolov8s.pt)")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--output", default="./runs/finetune", help="Training output directory")
    parser.add_argument("--device", default="", help="Device: cpu, 0, 0,1 etc. Empty = auto")
    return parser.parse_args()


def build_data_yaml(data_root: str) -> str:
    """Write a YOLO-format data.yaml and return its path."""
    data_root = Path(data_root).resolve()

    # --- Edit class names to match your labelling ---
    class_names = [
        "ball",
        "robot",
        "goal_post",
    ]

    config = {
        "path": str(data_root),
        "train": "images/train",
        "val": "images/val",
        "nc": len(class_names),
        "names": class_names,
    }

    yaml_path = data_root / "data.yaml"
    with open(yaml_path, "w") as f:
        yaml.dump(config, f, default_flow_style=False)

    print(f"data.yaml written to {yaml_path}")
    return str(yaml_path)


def finetune(args):
    from ultralytics import YOLO

    data_yaml = build_data_yaml(args.data)

    model = YOLO(args.model)

    results = model.train(
        data=data_yaml,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=args.output,
        name="exp",
        device=args.device if args.device else None,
        # Augmentation — helps bridge the sim-to-real gap
        degrees=10.0,       # Random rotation
        translate=0.1,      # Random translation
        scale=0.5,          # Random scale
        fliplr=0.5,         # Horizontal flip
        hsv_h=0.015,        # Hue jitter
        hsv_s=0.7,          # Saturation jitter
        hsv_v=0.4,          # Value (brightness) jitter
        mosaic=1.0,         # Mosaic augmentation
    )

    print(f"Training complete. Results saved to {args.output}")
    print(f"Best weights: {results.save_dir}/weights/best.pt")


if __name__ == "__main__":
    args = parse_args()
    finetune(args)
