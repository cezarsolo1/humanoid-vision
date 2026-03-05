#!/usr/bin/env python3
"""
Blender synthetic data renderer for humanoid robot vision.

Renders images of the Gaussian Splat scene from randomised viewpoints that
match the robot's camera perspective. Outputs images and camera metadata
for model fine-tuning.

Usage (headless):
    blender --background scene.blend --python render_synthetic.py -- \
        --output_dir ./synthetic_data --num_views 200 --image_size 640

Usage (from Blender Scripting tab):
    Run directly; edit CONFIG below.
"""

import bpy
import os
import json
import math
import random
import sys
import numpy as np
from mathutils import Matrix, Vector, Euler


# ---------------------------------------------------------------------------
# Configuration — edit these or pass via command-line args
# ---------------------------------------------------------------------------
CONFIG = {
    "output_dir": "./synthetic_data",
    "num_views": 200,
    "image_size": 640,          # Square output (pixels)
    "camera_height_m": 0.6,     # Robot camera height (metres)
    "field_radius_m": 5.0,      # Radius of the area to sample camera positions
    "fov_deg": 60.0,            # Horizontal field of view
    "seed": 42,
}


def parse_args():
    """Parse arguments passed after '--' in the blender command."""
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        return

    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default=CONFIG["output_dir"])
    parser.add_argument("--num_views", type=int, default=CONFIG["num_views"])
    parser.add_argument("--image_size", type=int, default=CONFIG["image_size"])
    parser.add_argument("--seed", type=int, default=CONFIG["seed"])
    args = parser.parse_args(argv)

    CONFIG["output_dir"] = args.output_dir
    CONFIG["num_views"] = args.num_views
    CONFIG["image_size"] = args.image_size
    CONFIG["seed"] = args.seed


def setup_camera(camera_obj):
    """Configure camera intrinsics from CONFIG."""
    cam = camera_obj.data
    cam.type = "PERSP"
    cam.lens_unit = "FOV"
    cam.angle = math.radians(CONFIG["fov_deg"])


def setup_render():
    """Configure render settings for fast, consistent output."""
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 64          # Low samples — fast render, sufficient for training data
    scene.render.resolution_x = CONFIG["image_size"]
    scene.render.resolution_y = CONFIG["image_size"]
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"


def random_camera_pose(rng: random.Random) -> tuple:
    """
    Sample a random camera position at robot eye-level looking toward the field.

    Returns (location, rotation_euler) as Blender-compatible tuples.
    """
    r = rng.uniform(0.5, CONFIG["field_radius_m"])
    theta = rng.uniform(0, 2 * math.pi)

    x = r * math.cos(theta)
    y = r * math.sin(theta)
    z = CONFIG["camera_height_m"]

    # Point camera toward a random spot near field centre
    target_x = rng.uniform(-1.0, 1.0)
    target_y = rng.uniform(-1.0, 1.0)
    target_z = 0.0

    direction = Vector((target_x - x, target_y - y, target_z - z))
    direction.normalize()

    # Build rotation: camera -Z points along direction, Y is up
    rot_quat = direction.to_track_quat("-Z", "Y")
    rot_euler = rot_quat.to_euler()

    return (x, y, z), tuple(rot_euler)


def camera_intrinsics_dict(camera_obj) -> dict:
    """Return a dict of camera intrinsic parameters for the current render config."""
    scene = bpy.context.scene
    W = scene.render.resolution_x
    H = scene.render.resolution_y
    cam = camera_obj.data

    # Focal length in pixels
    sensor_w = cam.sensor_width
    fl_mm = cam.lens
    fx = fl_mm / sensor_w * W
    fy = fx  # Square pixels

    return {
        "width": W,
        "height": H,
        "fx": fx,
        "fy": fy,
        "cx": W / 2.0,
        "cy": H / 2.0,
        "fov_deg": CONFIG["fov_deg"],
    }


def camera_extrinsics_dict(camera_obj) -> dict:
    """Return camera-to-world matrix as a flat list (row-major, 4x4)."""
    mat = camera_obj.matrix_world
    return {"c2w": [list(row) for row in mat]}


def render_dataset():
    """Main render loop — generates all views and saves metadata."""
    parse_args()
    random.seed(CONFIG["seed"])
    rng = random.Random(CONFIG["seed"])

    out_dir = CONFIG["output_dir"]
    img_dir = os.path.join(out_dir, "images")
    os.makedirs(img_dir, exist_ok=True)

    setup_render()

    # Get or create camera
    if "Camera" not in bpy.data.objects:
        bpy.ops.object.camera_add()
    camera_obj = bpy.data.objects["Camera"]
    bpy.context.scene.camera = camera_obj
    setup_camera(camera_obj)

    intrinsics = camera_intrinsics_dict(camera_obj)
    frames = []

    for i in range(CONFIG["num_views"]):
        loc, rot = random_camera_pose(rng)
        camera_obj.location = loc
        camera_obj.rotation_euler = rot
        bpy.context.view_layer.update()

        img_path = os.path.join(img_dir, f"{i:05d}.png")
        bpy.context.scene.render.filepath = img_path
        bpy.ops.render.render(write_still=True)

        frames.append({
            "file": f"images/{i:05d}.png",
            **camera_extrinsics_dict(camera_obj),
        })

        if (i + 1) % 10 == 0:
            print(f"Rendered {i + 1} / {CONFIG['num_views']}")

    # Save metadata
    metadata = {
        "intrinsics": intrinsics,
        "frames": frames,
    }
    with open(os.path.join(out_dir, "poses.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Done. {CONFIG['num_views']} images saved to {out_dir}")


if __name__ == "__main__":
    render_dataset()
