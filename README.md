# CustomSegFormer — High Bit-Depth Grayscale Segmentation

A PyTorch data pipeline for training [SegFormer](https://huggingface.co/docs/transformers/model_doc/segformer)
on **high bit-depth grayscale** imagery (12-bit / 16-bit TIFF or PNG), while
staying compatible with ImageNet pre-trained backbones.

## Why this exists

Pre-trained SegFormer weights expect 8-bit, 3-channel, ImageNet-normalized
input. Scientific / industrial / medical sensors often produce single-channel
12- or 16-bit images. This pipeline bridges that gap:

```
raw uint16  ->  dynamic range scaling (0-255)  ->  duplicate to 3 channels
            ->  Albumentations (resize/pad to 1024, ImageNet normalize)
            ->  SegformerImageProcessor (final tensors)
```

## Files

| File | Purpose |
| --- | --- |
| `preprocessing.py` | Load high bit-depth images/masks, percentile contrast stretch to uint8, grayscale → 3-channel. |
| `transforms.py` | Albumentations pipelines: aspect-preserving resize + pad to a multiple of 32, ImageNet normalization. |
| `dataset.py` | `HighBitDepthSegmentationDataset` + collate fn, integrating `SegformerImageProcessor`. |
| `visualize.py` | Verify contrast stretching and mask alignment with a 4-panel overlay. |
| `metrics.py` | Offline confusion-matrix IoU / F1 / precision / recall helpers. |
| `train.py` | Train + evaluate SegFormer (HF `Trainer`, `accelerate`, `evaluate`). |
| `inference.py` | Core tiled inference logic (preprocess, tile, stitch). |
| `predict.py` | CLI to run inference on an arbitrary image folder. |

## Install

```bash
pip install -r requirements.txt
```

## Dynamic range scaling

`scale_to_uint8` maps the *relevant* intensity range into `[0, 255]`:

- **Percentile mode (default):** clip to `[lower_percentile, upper_percentile]`
  (default 1st–99th), then linearly rescale. Robust to hot pixels / saturation.
- **Fixed mode:** pass explicit `clip_min` / `clip_max` (e.g. a known sensor
  range like `0`–`4095` for 12-bit) for consistent scaling across a dataset.
- `ignore_zero=True` excludes exact-zero background/padding from the window
  estimate.

> Tip: For reproducible results across a dataset, compute one global
> `(clip_min, clip_max)` window and pass it to the Dataset instead of
> per-image percentiles.

## Verify the contrast stretch

Always sanity-check the scaling before training:

```bash
python visualize.py --image data/images/sample.tif --mask data/masks/sample.png \
    --lower 1 --upper 99 --out preview.png --no-show
```

This renders: raw image (with intensity range), scaled 8-bit result, colorized
mask, and a scaled-image + mask overlay.

## Use the Dataset

```python
from torch.utils.data import DataLoader
from dataset import HighBitDepthSegmentationDataset, segmentation_collate_fn

train_ds = HighBitDepthSegmentationDataset(
    image_dir="data/images",
    mask_dir="data/masks",
    target_size=1024,          # multiple of 32
    train=True,
    lower_percentile=1.0,
    upper_percentile=99.0,
    # clip_min=0, clip_max=4095,   # alternatively, fix a 12-bit window
)

loader = DataLoader(
    train_ds, batch_size=2, shuffle=True, num_workers=4,
    collate_fn=segmentation_collate_fn,
)

batch = next(iter(loader))
print(batch["pixel_values"].shape)  # (B, 3, 1024, 1024)
print(batch["labels"].shape)        # (B, 1024, 1024)
```

Feed directly into a HF model:

```python
from transformers import SegformerForSemanticSegmentation

model = SegformerForSemanticSegmentation.from_pretrained(
    "nvidia/segformer-b0-finetuned-ade-512-512",
    num_labels=NUM_CLASSES,
    ignore_mismatched_sizes=True,
)
outputs = model(pixel_values=batch["pixel_values"], labels=batch["labels"])
loss = outputs.loss
```

## Train & evaluate

`train.py` wires the dataset into the Hugging Face `Trainer` with `accelerate`
(backend) and `evaluate` (mIoU). It loads a pre-trained `nvidia/mit-bX`
backbone, re-initializes a fresh segmentation head (`ignore_mismatched_sizes=True`),
logs validation loss + mIoU every epoch, and saves the best checkpoint by mIoU.

```bash
python train.py \
    --model-variant b0 --num-labels 3 \
    --label-names background,foreground,boundary \
    --train-images data/train/images --train-masks data/train/masks \
    --val-images   data/val/images   --val-masks   data/val/masks \
    --test-images  data/test/images  --test-masks  data/test/masks \
    --output-dir runs/segformer-b0 \
    --epochs 50 --batch-size 4 --grad-accum 4 --lr 6e-5 --fp16
```

Key options:

- `--model-variant {b0..b5}` — selects the MiT backbone; head is always re-init.
- `--num-labels` — number of classes (default 3).
- `--fp16` — mixed precision (auto-disabled if no CUDA is available).
- `--grad-accum` — gradient accumulation steps.
- `--pair-mode {stem,order}` — match image/mask files by filename stem
  (default) or by sorted order (use when stems differ, e.g. `cat_0`/`mask_0`).
- `--target-size` — square input, must be a multiple of 32 (default 1024).

After training, the best model + image processor are saved to
`<output-dir>/best_model/`.

### Test report & qualitative results

When `--test-images/--test-masks` are provided, the script runs the best model
on the test set and writes:

- `<output-dir>/test_report.md` / `.json` — mIoU, mean F1, accuracy, plus
  per-class IoU / F1 / precision / recall / support.
- `<output-dir>/test_visuals/sample_*.png` — Original | Ground Truth |
  Prediction triptychs (`--num-visuals` controls how many).

### Quick smoke test (bundled sample)

The `test_data/` sample has mismatched stems (`cat_0` vs `mask_0`) and 4 labels,
so use `--pair-mode order`:

```bash
python train.py --model-variant b0 --num-labels 4 \
    --train-images test_data/images --train-masks test_data/masks \
    --val-images   test_data/images --val-masks   test_data/masks \
    --test-images  test_data/images --test-masks  test_data/masks \
    --pair-mode order --target-size 512 --epochs 1 --batch-size 1 \
    --num-visuals 1 --output-dir runs/smoke
```

## Inference (arbitrary dataset)

There was no standalone inference script before; use **`predict.py`** to run a
trained checkpoint on any folder of high bit-depth images.

```bash
python predict.py \
    --model-dir runs/segformer-b0/best_model \
    --input-dir data/inference/images \
    --output-dir data/inference/predictions \
    --save-overlays
```

`--tile-size` defaults to the training `target_size` saved in
`preprocessing_config.json` inside the model directory (written automatically
by `train.py`). If you override `--tile-size`, a warning is emitted when it
differs from training. Small images use the same **Albumentations eval pipeline**
as validation (`LongestMaxSize` + square pad + ImageNet normalize), including
upscaling when the longest side is below `target_size`.

**Tiling behaviour:**
- If **both** height and width are `<= tile_size` (default 1024): the image is
  scaled/padded to 1024×1024 (same as validation), predicted, then mapped back
  to the original resolution.
- If **either** dimension exceeds `tile_size`: the contrast-stretched uint8
  image is split into **non-overlapping** `tile_size`×`tile_size` windows.
  Edge tiles are padded for the model, predictions are cropped and **stitched**
  into a full-resolution label map.

Outputs:
- `<output-dir>/masks/*_pred.tif` — integer label maps (same resolution as input)
- `<output-dir>/overlays/*_overlay.png` — optional qualitative review (with `--save-overlays`)

Use the same `--clip-min` / `--clip-max` or percentile settings as training for
consistent contrast stretching.

## Notes

- **Single normalization:** Albumentations performs resize/pad/normalize, so the
  `SegformerImageProcessor` is created with `do_resize/do_rescale/do_normalize=False`
  to avoid double-processing — it only formats final tensors.
- **Padded pixels:** mask padding uses `ignore_index=255` (SegFormer's default
  loss ignore index), so padded regions don't contribute to the loss.
- **Image/mask pairing:** files are matched by filename stem across
  `image_dir` / `mask_dir`.
