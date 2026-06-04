"""Albumentations transform pipelines for SegFormer training / inference.

All pipelines resize+pad to a square that is a multiple of 32 (default 1024)
and apply ImageNet normalization, matching the statistics SegFormer's
pre-trained backbone expects.
"""

from __future__ import annotations

import albumentations as A

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Ignore label used for padded mask regions; mirror SegFormer's default of 255.
DEFAULT_IGNORE_INDEX = 255


def _assert_multiple_of_32(size: int) -> None:
    if size % 32 != 0:
        raise ValueError(
            f"target_size must be a multiple of 32 for SegFormer, got {size}"
        )


def build_train_transform(
    target_size: int = 1024,
    ignore_index: int = DEFAULT_IGNORE_INDEX,
    augment: bool = True,
) -> A.Compose:
    """Training pipeline: optional augmentation + resize/pad + normalize.

    Aspect ratio is preserved (``LongestMaxSize``) and the image is padded to a
    square ``target_size`` x ``target_size`` canvas. Image padding uses 0;
    mask padding uses ``ignore_index`` so padded pixels are excluded from loss.
    """
    _assert_multiple_of_32(target_size)

    steps: list = []
    if augment:
        steps += [
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(
                brightness_limit=0.15, contrast_limit=0.15, p=0.3
            ),
            A.ShiftScaleRotate(
                shift_limit=0.05,
                scale_limit=0.10,
                rotate_limit=15,
                border_mode=0,
                value=0,
                mask_value=ignore_index,
                p=0.3,
            ),
        ]

    steps += [
        A.LongestMaxSize(max_size=target_size),
        A.PadIfNeeded(
            min_height=target_size,
            min_width=target_size,
            border_mode=0,
            value=0,
            mask_value=ignore_index,
        ),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD, max_pixel_value=255.0),
    ]
    return A.Compose(steps)


def build_eval_transform(
    target_size: int = 1024,
    ignore_index: int = DEFAULT_IGNORE_INDEX,
) -> A.Compose:
    """Validation/inference pipeline: deterministic resize/pad + normalize."""
    return build_train_transform(
        target_size=target_size, ignore_index=ignore_index, augment=False
    )
