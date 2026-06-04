"""Tiled inference for SegFormer on high bit-depth grayscale images.

For images whose height or width exceeds ``tile_size`` (default 1024), the
preprocessed uint8 image is split into non-overlapping tiles. Each tile is
padded to ``tile_size`` x ``tile_size``, run through the model, and the
predictions are stitched back into a full-resolution label map.

Smaller images (both dimensions <= tile_size) use the same resize/pad/normalize
path as validation training, then the prediction is cropped back to the
original resolution.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

from preprocessing import load_grayscale, scale_to_uint8, to_three_channel
from transforms import IMAGENET_MEAN, IMAGENET_STD, build_eval_transform

PathLike = Union[str, Path]
_IMAGE_EXTS = {".tif", ".tiff", ".png"}


def list_images(input_dir: PathLike) -> List[Path]:
    root = Path(input_dir)
    files = sorted(p for p in root.iterdir() if p.suffix.lower() in _IMAGE_EXTS)
    if not files:
        raise RuntimeError(f"No images found in {root}")
    return files


def iter_tiles(
    height: int, width: int, tile_size: int
) -> Iterator[Tuple[int, int, int, int]]:
    """Yield non-overlapping tile bounds ``(y0, x0, tile_h, tile_w)``."""
    for y0 in range(0, height, tile_size):
        for x0 in range(0, width, tile_size):
            th = min(tile_size, height - y0)
            tw = min(tile_size, width - x0)
            yield y0, x0, th, tw


def normalize_hwc(image_uint8: np.ndarray) -> np.ndarray:
    """Apply ImageNet normalization to an HWC uint8/float image."""
    mean = np.array(IMAGENET_MEAN, dtype=np.float32)
    std = np.array(IMAGENET_STD, dtype=np.float32)
    img = image_uint8.astype(np.float32)
    if img.max() > 1.0:
        img /= 255.0
    return (img - mean) / std


def pad_tile_to_size(
    tile: np.ndarray, tile_size: int, fill: int = 0
) -> np.ndarray:
    """Pad a HWC tile to ``(tile_size, tile_size, C)`` on the bottom/right."""
    h, w = tile.shape[:2]
    if h == tile_size and w == tile_size:
        return tile
    out = np.full((tile_size, tile_size, tile.shape[2]), fill, dtype=tile.dtype)
    out[:h, :w] = tile
    return out


def to_tensor(normalized_hwc: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(normalized_hwc.transpose(2, 0, 1)).unsqueeze(0).to(device)


@torch.no_grad()
def predict_logits(
    model: torch.nn.Module,
    pixel_values: torch.Tensor,
    output_size: Tuple[int, int],
) -> np.ndarray:
    """Run the model and return class indices at ``output_size`` (H, W)."""
    logits = model(pixel_values=pixel_values).logits
    logits = F.interpolate(
        logits, size=output_size, mode="bilinear", align_corners=False
    )
    return logits.argmax(dim=1).squeeze(0).cpu().numpy()


def preprocess_uint8(
    image_path: PathLike,
    lower_percentile: float = 1.0,
    upper_percentile: float = 99.0,
    clip_min: Optional[float] = None,
    clip_max: Optional[float] = None,
    ignore_zero: bool = False,
) -> np.ndarray:
    """Load a high bit-depth image and return a uint8 HWC array."""
    raw = load_grayscale(image_path)
    scaled = scale_to_uint8(
        raw,
        lower_percentile=lower_percentile,
        upper_percentile=upper_percentile,
        clip_min=clip_min,
        clip_max=clip_max,
        ignore_zero=ignore_zero,
    )
    return to_three_channel(scaled)


@torch.no_grad()
def predict_tiled(
    model: torch.nn.Module,
    image_uint8: np.ndarray,
    tile_size: int = 1024,
    canvas_size: Optional[int] = None,
    device: Optional[torch.device] = None,
) -> np.ndarray:
    """Predict a label map for a uint8 HWC image, tiling when necessary.

    Args:
        tile_size: Side length for non-overlapping tiles on large images.
        canvas_size: Side length for scaling/padding small images. Defaults to
            ``tile_size``. Should match the model's training ``target_size`` so
            the subject occupies the same fraction of the input canvas.
    """
    if tile_size % 32 != 0:
        raise ValueError(f"tile_size must be a multiple of 32, got {tile_size}")

    canvas_size = canvas_size or tile_size
    if canvas_size % 32 != 0:
        raise ValueError(f"canvas_size must be a multiple of 32, got {canvas_size}")

    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval().to(device)

    h, w = image_uint8.shape[:2]

    use_tiling = h > tile_size or w > tile_size
    if not use_tiling:
        return _predict_small_image(model, image_uint8, canvas_size, device)

    prediction = np.zeros((h, w), dtype=np.int64)
    for y0, x0, th, tw in iter_tiles(h, w, tile_size):
        tile = image_uint8[y0 : y0 + th, x0 : x0 + tw]
        padded = pad_tile_to_size(tile, tile_size)
        normalized = normalize_hwc(padded)
        tensor = to_tensor(normalized, device)
        tile_pred = predict_logits(model, tensor, output_size=(tile_size, tile_size))
        prediction[y0 : y0 + th, x0 : x0 + tw] = tile_pred[:th, :tw]

    return prediction


def _scaled_shape_after_longest_max_size(
    height: int, width: int, max_size: int
) -> Tuple[int, int]:
    """Match Albumentations ``LongestMaxSize`` output dimensions (before square pad)."""
    scale = max_size / max(height, width)
    return max(1, int(round(height * scale))), max(1, int(round(width * scale)))


def _predict_small_image(
    model: torch.nn.Module,
    image_uint8: np.ndarray,
    canvas_size: int,
    device: torch.device,
) -> np.ndarray:
    """Use the same resize/pad/normalize path as validation training, then predict.

    This mirrors ``build_eval_transform`` (``LongestMaxSize`` + ``PadIfNeeded``),
    which upscales small images so the longest side equals ``canvas_size`` — the
    same behaviour as ``HighBitDepthSegmentationDataset`` in eval mode.
    """
    import cv2

    h, w = image_uint8.shape[:2]
    transform = build_eval_transform(canvas_size)
    out = transform(image=image_uint8)
    canvas = out["image"]  # HWC float32, ImageNet-normalized

    tensor = torch.from_numpy(canvas.transpose(2, 0, 1)).unsqueeze(0).to(device)
    canvas_pred = predict_logits(model, tensor, output_size=(canvas_size, canvas_size))

    new_h, new_w = _scaled_shape_after_longest_max_size(h, w, canvas_size)
    cropped = canvas_pred[:new_h, :new_w]

    if (new_h, new_w) == (h, w):
        return cropped.astype(np.int64)
    restored = cv2.resize(
        cropped.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST
    )
    return restored.astype(np.int64)


def save_prediction(
    prediction: np.ndarray,
    out_path: PathLike,
) -> None:
    """Save an integer label map as TIFF or PNG."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = out_path.suffix.lower()

    if suffix in {".tif", ".tiff"}:
        import tifffile

        tifffile.imwrite(str(out_path), prediction.astype(np.uint16))
    else:
        import cv2

        cv2.imwrite(str(out_path), prediction.astype(np.uint8))
