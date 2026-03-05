# Synthetic Data Pipeline

Generate synthetic training images from real-world footage using Gaussian Splatting and Blender.

## Overview

```
Video / Images  →  Nerfstudio (splatfacto)  →  .ply splat  →  Blender  →  Synthetic images  →  Fine-tune model
```

---

## Step 1 — Capture Input

**Video:** ~2–3 min walk around the field, stable footage, good lighting.  
**Images:** 100–300 photos from varied angles, full field coverage.

---

## Step 2 — Train Gaussian Splat with Nerfstudio

```bash
pip install nerfstudio

# Process video into frames + camera poses (COLMAP)
ns-process-data video --data ./field.mp4 --output-dir ./data/field

# Or from images
ns-process-data images --data ./images/ --output-dir ./data/field

# Train
ns-train splatfacto --data ./data/field

# Export .ply
ns-export gaussian-splat \
  --load-config outputs/field/splatfacto/<timestamp>/config.yml \
  --output-dir exports/splat
```

This produces `exports/splat/splat.ply`.

---

## Step 3 — Import into Blender

1. Install the [Gaussian Splatting Blender addon](https://github.com/ReshotAI/gaussian-splatting-blender-addon)
2. **File → Import → Gaussian Splat (.ply)** → select `splat.ply`
3. Scale/position the splat to match real-world dimensions
4. Add robot/player models if needed for object detection training

---

## Step 4 — Render Synthetic Images

Run `render_synthetic.py` from inside Blender's scripting tab or via headless:

```bash
blender --background scene.blend --python render_synthetic.py -- \
  --output_dir ./synthetic_data \
  --num_views 200 \
  --image_size 640
```

The script renders images from random viewpoints and saves:
- `synthetic_data/images/` — rendered RGB frames
- `synthetic_data/poses.json` — camera intrinsics + extrinsics per frame

---

## Step 5 — Fine-tune the Model

Use the synthetic images to fine-tune your base detection model:

```bash
python finetune.py \
  --data ./synthetic_data \
  --model yolov8n.pt \
  --epochs 50 \
  --imgsz 640
```

See `finetune.py` for the full training script.

---

## Tips

- Render from low angles (robot eye-level ~0.6 m) to match the robot's actual viewpoint
- Vary lighting in Blender (HDRI rotation, sun angle) for robustness
- Mix synthetic and real images ~50/50 to avoid domain shift
- Use `--num_views 500+` for final training runs
