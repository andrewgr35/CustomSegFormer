"""PyTorch Dataset for high bit-depth grayscale semantic segmentation.

Flow per sample:
    1. Load 12/16-bit grayscale image + integer mask.
    2. Dynamic range scale -> uint8, duplicate to 3 channels (preprocessing.py).
    3. Albumentations: resize/pad to NxN (mult. of 32) + ImageNet normalize.
    4. SegformerImageProcessor: package into model-ready tensors.

Because Albumentations already performs resize / rescale / normalize, the
SegformerImageProcessor is configured with those steps disabled and used purely
for final tensor formatting (CHW transpose, label packaging).
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch.utils.data import Dataset

from preprocessing import load_mask, preprocess_image
from transforms import (
    DEFAULT_IGNORE_INDEX,
    build_eval_transform,
    build_train_transform,
)

try:
    from transformers import SegformerImageProcessor
except ImportError:  # pragma: no cover
    SegformerImageProcessor = None

PathLike = Union[str, Path]

_IMAGE_SUFFIXES = (".tif", ".tiff", ".png")


def _stem_index(paths: Sequence[Path]) -> dict:
    return {p.stem: p for p in paths}


def pair_images_and_masks(
    image_dir: PathLike,
    mask_dir: PathLike,
    image_suffixes: Sequence[str] = _IMAGE_SUFFIXES,
) -> List[Tuple[Path, Path]]:
    """Pair images with masks by matching file stem.

    Returns a sorted list of ``(image_path, mask_path)`` tuples.
    """
    image_dir, mask_dir = Path(image_dir), Path(mask_dir)
    images = sorted(
        p for p in image_dir.iterdir() if p.suffix.lower() in image_suffixes
    )
    masks = _stem_index(
        [p for p in mask_dir.iterdir() if p.suffix.lower() in image_suffixes]
    )

    pairs: List[Tuple[Path, Path]] = []
    for img in images:
        mask = masks.get(img.stem)
        if mask is None:
            raise FileNotFoundError(f"No mask found for image stem '{img.stem}'")
        pairs.append((img, mask))
    if not pairs:
        raise RuntimeError(f"No image/mask pairs found in {image_dir} / {mask_dir}")
    return pairs


class HighBitDepthSegmentationDataset(Dataset):
    """Semantic segmentation dataset for high bit-depth grayscale imagery.

    Args:
        image_dir / mask_dir: directories of images and masks (paired by stem).
            Ignored if ``pairs`` is provided explicitly.
        pairs: optional explicit list of ``(image_path, mask_path)`` tuples.
        target_size: square output size; must be a multiple of 32.
        train: selects the augmenting (True) or deterministic (False) pipeline.
        lower_percentile / upper_percentile: contrast-stretch window for scaling.
        clip_min / clip_max: explicit intensity bounds overriding percentiles.
        ignore_zero: exclude zero pixels when estimating the percentile window.
        ignore_index: label assigned to padded mask regions.
        transform: optional custom Albumentations Compose (overrides built-in).
        image_processor: optional pre-built SegformerImageProcessor.
        return_pixel_values_only: if True, __getitem__ returns just the tensors
            dict (no metadata), convenient for plain training loops.
    """

    def __init__(
        self,
        image_dir: Optional[PathLike] = None,
        mask_dir: Optional[PathLike] = None,
        pairs: Optional[Sequence[Tuple[PathLike, PathLike]]] = None,
        target_size: int = 1024,
        train: bool = True,
        lower_percentile: float = 1.0,
        upper_percentile: float = 99.0,
        clip_min: Optional[float] = None,
        clip_max: Optional[float] = None,
        ignore_zero: bool = False,
        ignore_index: int = DEFAULT_IGNORE_INDEX,
        transform: Optional[Callable] = None,
        image_processor: Optional["SegformerImageProcessor"] = None,
        return_pixel_values_only: bool = False,
    ) -> None:
        if pairs is not None:
            self.pairs = [(Path(i), Path(m)) for i, m in pairs]
        else:
            if image_dir is None or mask_dir is None:
                raise ValueError("Provide either `pairs` or `image_dir`+`mask_dir`.")
            self.pairs = pair_images_and_masks(image_dir, mask_dir)

        self.target_size = target_size
        self.lower_percentile = lower_percentile
        self.upper_percentile = upper_percentile
        self.clip_min = clip_min
        self.clip_max = clip_max
        self.ignore_zero = ignore_zero
        self.ignore_index = ignore_index
        self.return_pixel_values_only = return_pixel_values_only

        if transform is not None:
            self.transform = transform
        elif train:
            self.transform = build_train_transform(target_size, ignore_index)
        else:
            self.transform = build_eval_transform(target_size, ignore_index)

        self.image_processor = image_processor or self._default_processor(ignore_index)

    @staticmethod
    def _default_processor(ignore_index: int) -> "SegformerImageProcessor":
        if SegformerImageProcessor is None:
            raise ImportError(
                "transformers is required. Install with `pip install transformers`."
            )
        # All spatial / value transforms are handled by Albumentations, so the
        # HF processor only formats tensors here.
        return SegformerImageProcessor(
            do_resize=False,
            do_rescale=False,
            do_normalize=False,
            do_reduce_labels=False,
        )

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int):
        image_path, mask_path = self.pairs[idx]

        # 1-2. Load + dynamic range scale + 3-channel.
        image = preprocess_image(
            image_path,
            lower_percentile=self.lower_percentile,
            upper_percentile=self.upper_percentile,
            clip_min=self.clip_min,
            clip_max=self.clip_max,
            ignore_zero=self.ignore_zero,
        )
        mask = load_mask(mask_path)

        # 3. Albumentations: resize/pad + ImageNet normalization.
        augmented = self.transform(image=image, mask=mask)
        image_np = augmented["image"]  # HWC float32, normalized
        mask_np = augmented["mask"].astype(np.int64)

        # 4. SegformerImageProcessor for final tensor packaging.
        encoded = self.image_processor(
            images=image_np,
            segmentation_maps=mask_np,
            return_tensors="pt",
        )
        pixel_values = encoded["pixel_values"].squeeze(0)  # (3, H, W)
        labels = encoded["labels"].squeeze(0).long()       # (H, W)

        sample = {"pixel_values": pixel_values, "labels": labels}
        if self.return_pixel_values_only:
            return sample

        sample["image_path"] = str(image_path)
        sample["mask_path"] = str(mask_path)
        return sample


def segmentation_collate_fn(batch: Sequence[dict]) -> dict:
    """Collate fn that stacks tensors and keeps path metadata as lists."""
    out = {
        "pixel_values": torch.stack([b["pixel_values"] for b in batch]),
        "labels": torch.stack([b["labels"] for b in batch]),
    }
    if "image_path" in batch[0]:
        out["image_path"] = [b["image_path"] for b in batch]
        out["mask_path"] = [b["mask_path"] for b in batch]
    return out
