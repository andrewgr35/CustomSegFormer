"""Visualization utilities to verify dynamic range scaling and mask alignment.

Run as a script to inspect a single image/mask pair:

    python visualize.py --image path/to/img.tif --mask path/to/mask.png \
        --lower 1 --upper 99 --out preview.png

This renders four panels:
    1. Raw high bit-depth image (auto-display).
    2. Scaled 8-bit grayscale (the contrast-stretched result).
    3. Mask (colorized labels).
    4. Scaled image + mask overlay.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Union

import numpy as np

import matplotlib
import matplotlib.pyplot as plt

from preprocessing import load_grayscale, load_mask, scale_to_uint8

PathLike = Union[str, Path]


def _colorize_mask(mask: np.ndarray, num_colors: int = 20) -> np.ndarray:
    """Map an integer label mask to an RGB image using a tab20 colormap."""
    cmap = matplotlib.colormaps["tab20"].resampled(num_colors)
    norm = (mask % num_colors) / max(num_colors - 1, 1)
    rgb = (cmap(norm)[..., :3] * 255).astype(np.uint8)
    # Render label 0 (typical background) as black for clarity.
    rgb[mask == 0] = 0
    return rgb


def visualize_pair(
    image_path: PathLike,
    mask_path: PathLike,
    lower_percentile: float = 1.0,
    upper_percentile: float = 99.0,
    clip_min: Optional[float] = None,
    clip_max: Optional[float] = None,
    ignore_zero: bool = False,
    alpha: float = 0.5,
    out_path: Optional[PathLike] = None,
    show: bool = True,
) -> "plt.Figure":
    """Visualize raw image, scaled image, mask, and overlay side by side.

    Use this to confirm that the chosen percentile window stretches contrast
    sensibly and that the mask aligns with image structures.
    """
    raw = load_grayscale(image_path)
    mask = load_mask(mask_path)
    scaled = scale_to_uint8(
        raw,
        lower_percentile=lower_percentile,
        upper_percentile=upper_percentile,
        clip_min=clip_min,
        clip_max=clip_max,
        ignore_zero=ignore_zero,
    )

    mask_rgb = _colorize_mask(mask)
    overlay = np.repeat(scaled[:, :, None], 3, axis=2).astype(np.float32)
    fg = mask > 0
    overlay[fg] = (1 - alpha) * overlay[fg] + alpha * mask_rgb[fg].astype(np.float32)
    overlay = overlay.astype(np.uint8)

    fig, axes = plt.subplots(1, 4, figsize=(20, 6))

    im0 = axes[0].imshow(raw, cmap="gray")
    axes[0].set_title(f"Raw ({raw.dtype}, [{raw.min()}, {raw.max()}])")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    axes[1].imshow(scaled, cmap="gray", vmin=0, vmax=255)
    axes[1].set_title(
        f"Scaled uint8 (p{lower_percentile:g}-p{upper_percentile:g})"
    )

    axes[2].imshow(mask_rgb)
    axes[2].set_title(f"Mask ({int(mask.min())}-{int(mask.max())} labels)")

    axes[3].imshow(overlay)
    axes[3].set_title(f"Overlay (alpha={alpha:g})")

    for ax in axes:
        ax.axis("off")
    fig.tight_layout()

    if out_path is not None:
        fig.savefig(out_path, dpi=120, bbox_inches="tight")
        print(f"Saved visualization to {out_path}")
    if show:
        plt.show()
    return fig


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, help="Path to high bit-depth image.")
    parser.add_argument("--mask", required=True, help="Path to label mask.")
    parser.add_argument("--lower", type=float, default=1.0, help="Lower percentile.")
    parser.add_argument("--upper", type=float, default=99.0, help="Upper percentile.")
    parser.add_argument("--clip-min", type=float, default=None, help="Explicit min.")
    parser.add_argument("--clip-max", type=float, default=None, help="Explicit max.")
    parser.add_argument("--ignore-zero", action="store_true", help="Skip zero pixels.")
    parser.add_argument("--alpha", type=float, default=0.5, help="Overlay opacity.")
    parser.add_argument("--out", default=None, help="Output PNG path.")
    parser.add_argument("--no-show", action="store_true", help="Do not open a window.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.out and args.no_show:
        matplotlib.use("Agg")
    visualize_pair(
        image_path=args.image,
        mask_path=args.mask,
        lower_percentile=args.lower,
        upper_percentile=args.upper,
        clip_min=args.clip_min,
        clip_max=args.clip_max,
        ignore_zero=args.ignore_zero,
        alpha=args.alpha,
        out_path=args.out,
        show=not args.no_show,
    )


if __name__ == "__main__":
    main()
