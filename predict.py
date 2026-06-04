"""Run SegFormer inference on an arbitrary folder of high bit-depth images.

Images larger than the tile size are processed as non-overlapping tiles and
stitched into a full-resolution prediction mask.

Examples
--------
    python predict.py \
        --model-dir runs/smoke/best_model \
        --input-dir test_data/images \
        --output-dir runs/predictions \
        --save-overlays

    python predict.py \
        --model-dir runs/segformer-b0/best_model \
        --input-dir data/inference/images \
        --output-dir data/inference/predictions \
        --tile-size 1024 --clip-min 0 --clip-max 4095
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path
from typing import Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from transformers import SegformerForSemanticSegmentation

from inference import (
    list_images,
    predict_tiled,
    preprocess_uint8,
    save_prediction,
)
from training_config import load_training_config
from visualize import _colorize_mask


def save_overlay(
    image_uint8: np.ndarray,
    prediction: np.ndarray,
    out_path: Path,
    alpha: float = 0.5,
) -> None:
    """Save original grayscale (as RGB) with prediction overlay."""
    gray_rgb = np.repeat(image_uint8[:, :, 0:1], 3, axis=2)
    mask_rgb = _colorize_mask(prediction)
    overlay = gray_rgb.astype(np.float32)
    fg = prediction > 0
    overlay[fg] = (1 - alpha) * overlay[fg] + alpha * mask_rgb[fg].astype(np.float32)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(gray_rgb)
    axes[0].set_title("Input (scaled uint8)")
    axes[1].imshow(mask_rgb)
    axes[1].set_title("Prediction")
    axes[2].imshow(overlay.astype(np.uint8))
    axes[2].set_title(f"Overlay (alpha={alpha:g})")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def resolve_inference_sizes(
    model_dir: Path,
    tile_size_arg: Optional[int],
) -> Tuple[int, int, Optional[int]]:
    """Return ``(tile_size, canvas_size, training_target_size)`` with warnings."""
    cfg = load_training_config(model_dir)
    training_size = cfg.get("target_size") if cfg else None

    if tile_size_arg is None:
        tile_size = training_size or 1024
        if training_size is None:
            warnings.warn(
                f"No {model_dir / 'preprocessing_config.json'} found; "
                f"defaulting --tile-size to {tile_size}. "
                "Pass --tile-size explicitly or re-save the model after training."
            )
    else:
        tile_size = tile_size_arg
        if training_size is not None and tile_size != training_size:
            warnings.warn(
                f"--tile-size {tile_size} differs from training target_size "
                f"{training_size}. Large-image tiling will use {tile_size}; "
                f"small images still use canvas {training_size} to match training."
            )

    canvas_size = training_size or tile_size
    return tile_size, canvas_size, training_size


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-dir", required=True, help="Path to a saved checkpoint (e.g. runs/.../best_model).")
    p.add_argument("--input-dir", required=True, help="Folder of input images (.tif/.png).")
    p.add_argument("--output-dir", required=True, help="Folder for prediction masks (and optional overlays).")
    p.add_argument(
        "--tile-size",
        type=int,
        default=None,
        help="Tile side length for large images (multiple of 32). "
        "Defaults to training target_size from preprocessing_config.json, else 1024.",
    )
    p.add_argument("--lower-percentile", type=float, default=1.0)
    p.add_argument("--upper-percentile", type=float, default=99.0)
    p.add_argument("--clip-min", type=float, default=None)
    p.add_argument("--clip-max", type=float, default=None)
    p.add_argument("--ignore-zero", action="store_true")
    p.add_argument("--save-overlays", action="store_true", help="Save input/prediction/overlay PNGs.")
    p.add_argument("--suffix", default="_pred", help="Suffix appended to output mask filenames.")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_dir = Path(args.model_dir)
    output_dir = Path(args.output_dir)
    mask_dir = output_dir / "masks"
    overlay_dir = output_dir / "overlays"

    tile_size, canvas_size, training_size = resolve_inference_sizes(
        model_dir, args.tile_size
    )
    if tile_size % 32 != 0:
        raise ValueError("--tile-size must be a multiple of 32")
    if canvas_size % 32 != 0:
        raise ValueError("canvas_size must be a multiple of 32")

    cfg = load_training_config(model_dir) or {}
    lower_p = args.lower_percentile if args.lower_percentile != 1.0 else cfg.get("lower_percentile", 1.0)
    upper_p = args.upper_percentile if args.upper_percentile != 99.0 else cfg.get("upper_percentile", 99.0)
    clip_min = args.clip_min if args.clip_min is not None else cfg.get("clip_min")
    clip_max = args.clip_max if args.clip_max is not None else cfg.get("clip_max")
    ignore_zero = args.ignore_zero or cfg.get("ignore_zero", False)

    print(f"[model] loading from {model_dir} on {device}")
    if training_size is not None:
        print(
            f"[config] training target_size={training_size}; "
            f"tile_size={tile_size}; canvas_size={canvas_size}"
        )
    else:
        print(f"[config] tile_size={tile_size}; canvas_size={canvas_size}")

    model = SegformerForSemanticSegmentation.from_pretrained(str(model_dir))
    model.eval().to(device)

    images = list_images(args.input_dir)
    print(f"[data] {len(images)} image(s) in {args.input_dir}")

    for image_path in images:
        print(f"[infer] {image_path.name}")
        image_uint8 = preprocess_uint8(
            image_path,
            lower_percentile=lower_p,
            upper_percentile=upper_p,
            clip_min=clip_min,
            clip_max=clip_max,
            ignore_zero=ignore_zero,
        )
        h, w = image_uint8.shape[:2]
        tiled = h > tile_size or w > tile_size
        if tiled:
            print(f"        tiling {w}x{h} -> non-overlapping {tile_size}x{tile_size} windows")
        elif canvas_size != tile_size:
            print(
                f"        small image {w}x{h} -> canvas {canvas_size}x{canvas_size} "
                f"(training resolution, not tile_size {tile_size})"
            )

        prediction = predict_tiled(
            model,
            image_uint8,
            tile_size=tile_size,
            canvas_size=canvas_size,
            device=device,
        )

        out_name = f"{image_path.stem}{args.suffix}{image_path.suffix}"
        mask_path = mask_dir / out_name
        save_prediction(prediction, mask_path)
        print(f"        saved mask -> {mask_path}")

        if args.save_overlays:
            overlay_path = overlay_dir / f"{image_path.stem}_overlay.png"
            save_overlay(image_uint8, prediction, overlay_path)
            print(f"        saved overlay -> {overlay_path}")

    print(f"[done] predictions in {mask_dir}")


if __name__ == "__main__":
    main()
