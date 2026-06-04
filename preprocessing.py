"""Preprocessing utilities for high bit-depth grayscale semantic segmentation.

This module handles the conversion from high-precision sensor data
(12-bit / 16-bit grayscale TIFF or PNG) into an 8-bit, 3-channel RGB-style
array that is compatible with ImageNet pre-trained SegFormer backbones.

Pipeline:
    raw uint16/uint12  ->  dynamic range scaling  ->  uint8 (0-255)  ->  3-channel
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np

try:
    import tifffile
except ImportError:  # pragma: no cover - optional but recommended for TIFF
    tifffile = None

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

PathLike = Union[str, Path]

_TIFF_SUFFIXES = {".tif", ".tiff"}


# --------------------------------------------------------------------------- #
# I/O
# --------------------------------------------------------------------------- #
def load_grayscale(path: PathLike) -> np.ndarray:
    """Load a high bit-depth grayscale image without dropping precision.

    Supports 8/12/16-bit TIFF and PNG. 12-bit data is assumed to be stored in a
    16-bit container (values in ``[0, 4095]``), which is preserved as-is.

    Returns:
        A 2-D ``np.ndarray`` (H, W). Multi-channel inputs are reduced to a
        single luminance channel.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")

    suffix = path.suffix.lower()

    if suffix in _TIFF_SUFFIXES:
        if tifffile is None:
            raise ImportError("tifffile is required to read TIFF images.")
        img = tifffile.imread(str(path))
    else:
        if cv2 is None:
            raise ImportError("opencv-python is required to read non-TIFF images.")
        # ANYDEPTH preserves 16-bit; UNCHANGED keeps original channels.
        img = cv2.imread(str(path), cv2.IMREAD_ANYDEPTH | cv2.IMREAD_UNCHANGED)
        if img is None:
            raise IOError(f"Failed to decode image: {path}")

    img = np.asarray(img)

    # Collapse any channel dimension to a single grayscale plane.
    if img.ndim == 3:
        # Take luminance if it looks like RGB, else first channel.
        if img.shape[-1] >= 3:
            img = img[..., :3].mean(axis=-1)
        else:
            img = img[..., 0]
    elif img.ndim != 2:
        raise ValueError(f"Unexpected image shape {img.shape} for {path}")

    return img


def load_mask(path: PathLike) -> np.ndarray:
    """Load a segmentation mask as a 2-D integer label array (H, W)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Mask not found: {path}")

    suffix = path.suffix.lower()
    if suffix in _TIFF_SUFFIXES:
        if tifffile is None:
            raise ImportError("tifffile is required to read TIFF masks.")
        mask = tifffile.imread(str(path))
    else:
        if cv2 is None:
            raise ImportError("opencv-python is required to read non-TIFF masks.")
        mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if mask is None:
            raise IOError(f"Failed to decode mask: {path}")

    mask = np.asarray(mask)
    if mask.ndim == 3:
        mask = mask[..., 0]
    return mask.astype(np.int64)


# --------------------------------------------------------------------------- #
# Dynamic range scaling (contrast stretching)
# --------------------------------------------------------------------------- #
def compute_intensity_window(
    image: np.ndarray,
    lower_percentile: float = 1.0,
    upper_percentile: float = 99.0,
    ignore_zero: bool = False,
) -> Tuple[float, float]:
    """Estimate the relevant intensity window via robust percentiles.

    Percentile clipping ignores rare extreme pixels (hot pixels, saturation)
    so the bulk of the signal occupies the full 0-255 range after scaling.

    Args:
        image: 2-D high bit-depth array.
        lower_percentile / upper_percentile: window bounds in ``[0, 100]``.
        ignore_zero: if True, exclude exact-zero pixels (common background /
            padding) when estimating percentiles.

    Returns:
        ``(lo, hi)`` intensity bounds.
    """
    data = image.astype(np.float64)
    if ignore_zero:
        nonzero = data[data > 0]
        if nonzero.size > 0:
            data = nonzero

    lo = float(np.percentile(data, lower_percentile))
    hi = float(np.percentile(data, upper_percentile))
    if hi <= lo:
        hi = lo + 1.0  # avoid divide-by-zero on flat images
    return lo, hi


def scale_to_uint8(
    image: np.ndarray,
    lower_percentile: float = 1.0,
    upper_percentile: float = 99.0,
    clip_min: Optional[float] = None,
    clip_max: Optional[float] = None,
    ignore_zero: bool = False,
) -> np.ndarray:
    """Map a high bit-depth image into an 8-bit (0-255) distribution.

    The "relevant" intensity range is determined either by explicit bounds
    (``clip_min`` / ``clip_max``) or by robust percentiles. Values are clipped
    to the window and linearly rescaled to ``[0, 255]``.

    Args:
        image: 2-D high bit-depth array (any integer/float dtype).
        lower_percentile / upper_percentile: used only when bounds are None.
        clip_min / clip_max: explicit window override (e.g. fixed sensor range).
        ignore_zero: forwarded to percentile estimation.

    Returns:
        ``np.uint8`` array of identical (H, W) shape.
    """
    if clip_min is None or clip_max is None:
        lo, hi = compute_intensity_window(
            image, lower_percentile, upper_percentile, ignore_zero
        )
        clip_min = lo if clip_min is None else clip_min
        clip_max = hi if clip_max is None else clip_max

    if clip_max <= clip_min:
        clip_max = clip_min + 1.0

    scaled = (image.astype(np.float32) - clip_min) / (clip_max - clip_min)
    scaled = np.clip(scaled, 0.0, 1.0)
    return np.round(scaled * 255.0).astype(np.uint8)


def to_three_channel(image_uint8: np.ndarray) -> np.ndarray:
    """Duplicate a single grayscale channel into a 3-channel RGB-style array.

    Returns:
        ``np.uint8`` array of shape (H, W, 3).
    """
    if image_uint8.ndim != 2:
        raise ValueError(f"Expected 2-D grayscale, got shape {image_uint8.shape}")
    return np.repeat(image_uint8[:, :, None], 3, axis=2)


def preprocess_image(
    path: PathLike,
    lower_percentile: float = 1.0,
    upper_percentile: float = 99.0,
    clip_min: Optional[float] = None,
    clip_max: Optional[float] = None,
    ignore_zero: bool = False,
) -> np.ndarray:
    """Full image pipeline: load -> dynamic range scale -> 3-channel uint8.

    Returns:
        ``np.uint8`` array of shape (H, W, 3) ready for Albumentations.
    """
    raw = load_grayscale(path)
    scaled = scale_to_uint8(
        raw,
        lower_percentile=lower_percentile,
        upper_percentile=upper_percentile,
        clip_min=clip_min,
        clip_max=clip_max,
        ignore_zero=ignore_zero,
    )
    return to_three_channel(scaled)
