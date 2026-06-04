#!/usr/bin/env python3
"""
process_mask.py

Reads `raw_mask_ij.tif` (or provided input), sets all pixel values not equal
to 1, 2, or 3 to 0, and writes the result as an 8-bit TIFF named `mask_0.tif`
by default.

Usage:
  python process_mask.py --input path/to/raw_mask_ij.tif --output path/to/mask_0.tif

If `tifffile` is not available, the script falls back to Pillow for reading/saving.
"""
import argparse
import sys
import numpy as np

def load_image(path):
    try:
        import tifffile as tiff
        arr = tiff.imread(path)
        return arr
    except Exception:
        try:
            from PIL import Image
        except Exception as e:
            raise RuntimeError("Neither tifffile nor Pillow is available to read TIFFs") from e
        img = Image.open(path)
        return np.array(img)

def save_image(path, arr):
    try:
        import tifffile as tiff
        tiff.imwrite(path, arr.astype(np.uint8))
    except Exception:
        from PIL import Image
        Image.fromarray(arr.astype(np.uint8)).save(path, format='TIFF')

def process_array(arr):
    # If input is multi-page (3D stack) or multi-channel, handle most common cases.
    # We expect a 2D label mask. If arr is 3D and last dim > 1, warn and use first channel.
    if arr.ndim == 3 and arr.shape[2] > 1:
        print("Input image has multiple channels; processing the first channel only.")
        arr = arr[..., 0]
    # If it's a multi-page tiff with shape (pages, H, W), process each page.
    if arr.ndim == 3 and not (arr.shape[2] > 1):
        # Treat as stack (Pages, H, W)
        out = np.zeros_like(arr, dtype=np.uint8)
        for i in range(arr.shape[0]):
            out[i] = np.where(np.isin(arr[i], [1,2,3]), arr[i], 0)
        return out

    out = np.where(np.isin(arr, [1,2,3]), arr, 0).astype(np.uint8)
    return out

def main():
    parser = argparse.ArgumentParser(description="Keep only labels 1, 2, 3 in a mask TIFF; set others to 0.")
    parser.add_argument('--input', '-i', default='raw_mask_ij.tif', help='Input TIFF path (default: raw_mask_ij.tif)')
    parser.add_argument('--output', '-o', default='mask_0.tif', help='Output TIFF path (default: mask_0.tif)')
    args = parser.parse_args()

    try:
        arr = load_image(args.input)
    except Exception as e:
        print(f"Error reading input '{args.input}': {e}")
        sys.exit(2)

    out = process_array(arr)

    try:
        save_image(args.output, out)
    except Exception as e:
        print(f"Error saving output '{args.output}': {e}")
        sys.exit(3)

    print(f"Saved processed mask to '{args.output}' (dtype={out.dtype}, shape={out.shape})")

if __name__ == '__main__':
    main()
