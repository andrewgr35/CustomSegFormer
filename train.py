"""Train & evaluate SegFormer on high bit-depth grayscale segmentation data.

Uses Hugging Face ``transformers`` (Trainer), ``accelerate`` (backend), and
``evaluate`` (mIoU). Designed around the project's
``HighBitDepthSegmentationDataset``.

Examples
--------
Train B0 with 3 classes, fp16 + grad accumulation, then test:

    python train.py \
        --model-variant b0 --num-labels 3 \
        --train-images data/train/images --train-masks data/train/masks \
        --val-images   data/val/images   --val-masks   data/val/masks \
        --test-images  data/test/images  --test-masks  data/test/masks \
        --output-dir runs/segformer-b0 \
        --epochs 50 --batch-size 4 --grad-accum 4 --fp16

Quick smoke test on the bundled sample (stems differ, so pair by order):

    python train.py --model-variant b0 --num-labels 4 \
        --train-images test_data/images --train-masks test_data/masks \
        --val-images   test_data/images --val-masks   test_data/masks \
        --test-images  test_data/images --test-masks  test_data/masks \
        --pair-mode order --target-size 512 --epochs 1 --batch-size 1 \
        --output-dir runs/smoke
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from transformers import (
    SegformerForSemanticSegmentation,
    SegformerImageProcessor,
    Trainer,
    TrainingArguments,
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dataset import HighBitDepthSegmentationDataset, segmentation_collate_fn
from metrics import confusion_matrix, format_report, metrics_from_confusion
from training_config import build_training_config, save_training_config
from transforms import IMAGENET_MEAN, IMAGENET_STD
from visualize import _colorize_mask

_IMAGE_EXTS = (".tif", ".tiff", ".png")


# --------------------------------------------------------------------------- #
# Pairing
# --------------------------------------------------------------------------- #
def build_pairs(image_dir: str, mask_dir: str, mode: str) -> List[Tuple[Path, Path]]:
    """Pair images and masks either by filename stem or by sorted order."""
    images = sorted(
        p for p in Path(image_dir).iterdir() if p.suffix.lower() in _IMAGE_EXTS
    )
    masks = sorted(
        p for p in Path(mask_dir).iterdir() if p.suffix.lower() in _IMAGE_EXTS
    )
    if not images or not masks:
        raise RuntimeError(f"No images/masks found in {image_dir} / {mask_dir}")

    if mode == "order":
        if len(images) != len(masks):
            raise ValueError(
                f"pair-mode=order requires equal counts: "
                f"{len(images)} images vs {len(masks)} masks"
            )
        return list(zip(images, masks))

    # stem mode
    mask_by_stem = {m.stem: m for m in masks}
    pairs = []
    for img in images:
        if img.stem not in mask_by_stem:
            raise FileNotFoundError(f"No mask with stem '{img.stem}' in {mask_dir}")
        pairs.append((img, mask_by_stem[img.stem]))
    return pairs


def make_dataset(
    args: argparse.Namespace,
    image_dir: str,
    mask_dir: str,
    train: bool,
    image_processor: SegformerImageProcessor,
    return_paths: bool = False,
) -> HighBitDepthSegmentationDataset:
    pairs = build_pairs(image_dir, mask_dir, args.pair_mode)
    return HighBitDepthSegmentationDataset(
        pairs=pairs,
        target_size=args.target_size,
        train=train,
        lower_percentile=args.lower_percentile,
        upper_percentile=args.upper_percentile,
        clip_min=args.clip_min,
        clip_max=args.clip_max,
        ignore_zero=args.ignore_zero,
        ignore_index=args.ignore_index,
        image_processor=image_processor,
        return_pixel_values_only=not return_paths,
    )


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
def build_model(
    variant: str, num_labels: int, label_names: List[str]
) -> SegformerForSemanticSegmentation:
    id2label = {i: label_names[i] for i in range(num_labels)}
    label2id = {v: k for k, v in id2label.items()}
    model_name = f"nvidia/mit-{variant}"
    print(f"[model] loading {model_name} with {num_labels} labels")
    return SegformerForSemanticSegmentation.from_pretrained(
        model_name,
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,  # re-init the segmentation head
    )


# --------------------------------------------------------------------------- #
# Metrics for Trainer
# --------------------------------------------------------------------------- #
def make_preprocess_logits_fn():
    """Upsample logits to label resolution and argmax (saves eval memory)."""

    def _fn(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        if isinstance(logits, (tuple, list)):
            logits = logits[0]
        logits = F.interpolate(
            logits, size=labels.shape[-2:], mode="bilinear", align_corners=False
        )
        return logits.argmax(dim=1)

    return _fn


def make_compute_metrics(num_labels: int, ignore_index: int):
    """Per-epoch metric fn. Prefers HF ``evaluate``; falls back if offline."""
    metric = None
    try:
        import evaluate

        metric = evaluate.load("mean_iou")
        print("[metrics] using evaluate.load('mean_iou')")
    except Exception as exc:  # offline / hub unavailable
        warnings.warn(
            f"Could not load evaluate 'mean_iou' ({exc}); "
            "using offline confusion-matrix mIoU instead."
        )

    def _compute(eval_pred) -> Dict[str, float]:
        preds, labels = eval_pred  # preds already argmaxed at label resolution
        preds = np.asarray(preds)
        labels = np.asarray(labels)

        if metric is not None:
            res = metric.compute(
                predictions=list(preds),
                references=list(labels),
                num_labels=num_labels,
                ignore_index=ignore_index,
                reduce_labels=False,
            )
            return {
                "mean_iou": float(res["mean_iou"]),
                "mean_accuracy": float(res["mean_accuracy"]),
                "overall_accuracy": float(res["overall_accuracy"]),
            }

        cm = confusion_matrix(preds, labels, num_labels, ignore_index)
        m = metrics_from_confusion(cm)
        return {
            "mean_iou": m["mean_iou"],
            "mean_accuracy": m["mean_accuracy"],
            "overall_accuracy": m["overall_accuracy"],
        }

    return _compute


# --------------------------------------------------------------------------- #
# Visualization of test predictions
# --------------------------------------------------------------------------- #
def _denormalize(pixel_values: torch.Tensor) -> np.ndarray:
    """Undo ImageNet normalization -> uint8 HWC for display."""
    mean = np.array(IMAGENET_MEAN, dtype=np.float32)
    std = np.array(IMAGENET_STD, dtype=np.float32)
    img = pixel_values.cpu().numpy().transpose(1, 2, 0) * std + mean
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


def save_triptych(
    pixel_values: torch.Tensor,
    gt: np.ndarray,
    pred: np.ndarray,
    out_path: Path,
) -> None:
    """Save Original | Ground Truth | Prediction side by side."""
    image = _denormalize(pixel_values)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(image)
    axes[0].set_title("Original Image")
    axes[1].imshow(_colorize_mask(gt))
    axes[1].set_title("Ground Truth")
    axes[2].imshow(_colorize_mask(pred))
    axes[2].set_title("Prediction")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Test evaluation
# --------------------------------------------------------------------------- #
@torch.no_grad()
def evaluate_test(
    model: SegformerForSemanticSegmentation,
    test_dataset: HighBitDepthSegmentationDataset,
    output_dir: Path,
    num_labels: int,
    ignore_index: int,
    label_names: List[str],
    num_visuals: int,
    batch_size: int,
    device: torch.device,
) -> Dict:
    """Run the model on the test set, build a report, and save sample visuals."""
    model.eval().to(device)
    loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=segmentation_collate_fn,
    )

    vis_dir = output_dir / "test_visuals"
    vis_dir.mkdir(parents=True, exist_ok=True)

    cm = np.zeros((num_labels, num_labels), dtype=np.int64)
    n_vis = 0

    for batch in loader:
        pixel_values = batch["pixel_values"].to(device)
        labels = batch["labels"]  # (B, H, W) on CPU
        logits = model(pixel_values=pixel_values).logits
        logits = F.interpolate(
            logits, size=labels.shape[-2:], mode="bilinear", align_corners=False
        )
        preds = logits.argmax(dim=1).cpu().numpy()
        gts = labels.numpy()

        cm += confusion_matrix(preds, gts, num_labels, ignore_index)

        for i in range(pixel_values.size(0)):
            if n_vis >= num_visuals:
                break
            save_triptych(
                batch["pixel_values"][i],
                gts[i],
                preds[i],
                vis_dir / f"sample_{n_vis:03d}.png",
            )
            n_vis += 1

    report = metrics_from_confusion(cm, label_names)
    report_text = format_report(report)
    print("\n===== TEST CLASSIFICATION REPORT =====\n" + report_text + "\n")

    (output_dir / "test_report.json").write_text(json.dumps(report, indent=2))
    (output_dir / "test_report.md").write_text(report_text + "\n")
    print(f"[test] report -> {output_dir/'test_report.md'}")
    print(f"[test] {n_vis} sample visuals -> {vis_dir}")
    return report


# --------------------------------------------------------------------------- #
# Args
# --------------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    # Model
    p.add_argument("--model-variant", default="b0",
                   choices=["b0", "b1", "b2", "b3", "b4", "b5"],
                   help="SegFormer MiT backbone variant.")
    p.add_argument("--num-labels", type=int, default=3, help="Number of classes.")
    p.add_argument("--label-names", default=None,
                   help="Comma-separated class names (len must == num-labels).")

    # Data
    p.add_argument("--train-images", required=True)
    p.add_argument("--train-masks", required=True)
    p.add_argument("--val-images", required=True)
    p.add_argument("--val-masks", required=True)
    p.add_argument("--test-images", default=None)
    p.add_argument("--test-masks", default=None)
    p.add_argument("--pair-mode", default="stem", choices=["stem", "order"],
                   help="Pair images/masks by filename stem or by sorted order.")

    # Preprocessing
    p.add_argument("--target-size", type=int, default=1024,
                   help="Square input size (multiple of 32).")
    p.add_argument("--lower-percentile", type=float, default=1.0)
    p.add_argument("--upper-percentile", type=float, default=99.0)
    p.add_argument("--clip-min", type=float, default=None)
    p.add_argument("--clip-max", type=float, default=None)
    p.add_argument("--ignore-zero", action="store_true")
    p.add_argument("--ignore-index", type=int, default=255)

    # Training
    p.add_argument("--output-dir", default="runs/segformer")
    p.add_argument("--epochs", type=float, default=50)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--eval-batch-size", type=int, default=None)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=6e-5)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--warmup-steps", type=int, default=0,
                   help="LR warmup steps (transformers v5.2+ prefers this over warmup_ratio).")
    p.add_argument("--fp16", action="store_true", help="Mixed precision (CUDA only).")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--logging-steps", type=int, default=10)
    p.add_argument("--save-total-limit", type=int, default=2)

    # Flow
    p.add_argument("--no-train", action="store_true", help="Skip training.")
    p.add_argument("--no-test", action="store_true", help="Skip test evaluation.")
    p.add_argument("--num-visuals", type=int, default=6,
                   help="Number of qualitative test triptychs to save.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.target_size % 32 != 0:
        raise ValueError("--target-size must be a multiple of 32")

    if args.label_names:
        label_names = [s.strip() for s in args.label_names.split(",")]
        if len(label_names) != args.num_labels:
            raise ValueError("--label-names count must equal --num-labels")
    else:
        label_names = [f"class_{i}" for i in range(args.num_labels)]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fp16 = args.fp16
    if fp16 and device.type != "cuda":
        warnings.warn("fp16 requested but CUDA is unavailable; disabling fp16.")
        fp16 = False

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Albumentations handles resize/rescale/normalize; processor only formats tensors.
    image_processor = SegformerImageProcessor(
        do_resize=False, do_rescale=False, do_normalize=False, do_reduce_labels=False
    )

    model = build_model(args.model_variant, args.num_labels, label_names)

    train_ds = make_dataset(args, args.train_images, args.train_masks,
                            train=True, image_processor=image_processor)
    val_ds = make_dataset(args, args.val_images, args.val_masks,
                          train=False, image_processor=image_processor)
    print(f"[data] train={len(train_ds)}  val={len(val_ds)}")

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size or args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        fp16=fp16,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=args.save_total_limit,
        load_best_model_at_end=True,
        metric_for_best_model="mean_iou",
        greater_is_better=True,
        logging_steps=args.logging_steps,
        dataloader_num_workers=args.num_workers,
        remove_unused_columns=False,
        seed=args.seed,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=segmentation_collate_fn,
        processing_class=image_processor,
        compute_metrics=make_compute_metrics(args.num_labels, args.ignore_index),
        preprocess_logits_for_metrics=make_preprocess_logits_fn(),
    )

    if not args.no_train:
        trainer.train()
        best_dir = output_dir / "best_model"
        trainer.save_model(str(best_dir))
        image_processor.save_pretrained(str(best_dir))
        cfg_path = save_training_config(best_dir, build_training_config(args))
        print(f"[train] best model saved -> {best_dir}")
        print(f"[train] preprocessing config -> {cfg_path}")

    if not args.no_test and args.test_images and args.test_masks:
        test_ds = make_dataset(
            args, args.test_images, args.test_masks,
            train=False, image_processor=image_processor, return_paths=False,
        )
        print(f"[data] test={len(test_ds)}")
        evaluate_test(
            model=trainer.model,
            test_dataset=test_ds,
            output_dir=output_dir,
            num_labels=args.num_labels,
            ignore_index=args.ignore_index,
            label_names=label_names,
            num_visuals=args.num_visuals,
            batch_size=args.eval_batch_size or args.batch_size,
            device=device,
        )


if __name__ == "__main__":
    main()
