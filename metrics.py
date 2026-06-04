"""Confusion-matrix based segmentation metrics (offline, dependency-light).

Used both for per-epoch validation logging and the final test report, so the
numbers are computed identically in both places. The HF ``evaluate`` library is
used as the primary mIoU source during training (see ``train.py``); this module
is the offline-safe fallback and the source of per-class IoU / F1 detail.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np


def confusion_matrix(
    predictions: np.ndarray,
    references: np.ndarray,
    num_labels: int,
    ignore_index: int = 255,
) -> np.ndarray:
    """Accumulate an (num_labels x num_labels) confusion matrix.

    Rows are ground-truth classes, columns are predictions. Pixels equal to
    ``ignore_index`` (and any out-of-range labels) are excluded.
    """
    pred = np.asarray(predictions).reshape(-1)
    ref = np.asarray(references).reshape(-1)

    valid = (ref != ignore_index) & (ref >= 0) & (ref < num_labels)
    pred = np.clip(pred[valid], 0, num_labels - 1)
    ref = ref[valid]

    idx = ref.astype(np.int64) * num_labels + pred.astype(np.int64)
    cm = np.bincount(idx, minlength=num_labels * num_labels)
    return cm.reshape(num_labels, num_labels)


def metrics_from_confusion(
    cm: np.ndarray,
    label_names: Optional[List[str]] = None,
) -> Dict:
    """Derive IoU, F1, precision, recall and accuracy from a confusion matrix.

    Returns a dict with headline scalars plus per-class arrays. Classes that
    never appear (no GT and no prediction) yield NaN and are excluded from the
    macro means.
    """
    cm = cm.astype(np.float64)
    num_labels = cm.shape[0]

    tp = np.diag(cm)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp

    with np.errstate(divide="ignore", invalid="ignore"):
        iou = tp / (tp + fp + fn)
        f1 = 2 * tp / (2 * tp + fp + fn)
        precision = tp / (tp + fp)
        recall = tp / (tp + fn)

    present = (cm.sum(axis=1) + cm.sum(axis=0)) > 0
    total = cm.sum()
    overall_accuracy = float(tp.sum() / total) if total > 0 else float("nan")

    if label_names is None:
        label_names = [f"class_{i}" for i in range(num_labels)]

    return {
        "mean_iou": float(np.nanmean(np.where(present, iou, np.nan))),
        "mean_f1": float(np.nanmean(np.where(present, f1, np.nan))),
        "mean_accuracy": float(np.nanmean(np.where(present, recall, np.nan))),
        "overall_accuracy": overall_accuracy,
        "per_class": {
            label_names[i]: {
                "iou": float(iou[i]),
                "f1": float(f1[i]),
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "support": int(cm[i].sum()),
            }
            for i in range(num_labels)
        },
    }


def format_report(metrics: Dict) -> str:
    """Render a human-readable classification report (Markdown table)."""
    lines = [
        f"Mean IoU         : {metrics['mean_iou']:.4f}",
        f"Mean F1          : {metrics['mean_f1']:.4f}",
        f"Mean Accuracy    : {metrics['mean_accuracy']:.4f}",
        f"Overall Accuracy : {metrics['overall_accuracy']:.4f}",
        "",
        "| Class | IoU | F1 | Precision | Recall | Support |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, m in metrics["per_class"].items():
        lines.append(
            f"| {name} | {m['iou']:.4f} | {m['f1']:.4f} | "
            f"{m['precision']:.4f} | {m['recall']:.4f} | {m['support']} |"
        )
    return "\n".join(lines)
