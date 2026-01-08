# Brightfield Wound Healing Assay Analyzer

This project analyzes **2D brightfield microscopy** images from a wound-healing (scratch) assay.

It performs three main tasks:
1. **Measure scratch (wound) width** in inches.
2. **Draw a centered square ROI** aligned with the scratch (default **0.86 × 0.86 inches**).
3. **Count cells inside the ROI**, including cells that touch/intersect the ROI border.

The tool also saves **intermediary “debug” images** so you can visually confirm each step.

## What you need
- Python 3.9+ recommended (works on Windows and macOS)

## Setup (Windows PowerShell)
```powershell
cd c:\Users\pmahoney\code\cell_counting
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Setup (macOS / Linux)
```bash
cd /path/to/cell_counting
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Basic usage
```bash
python analyze_image.py inputs/lowserum_lps_5x_t0_1_121825.jpg --outdir outputs
```

This creates a **new subfolder per run**, named like:
`outputs/<image_name>_<timestamp>/`

Inside that run folder:
- `results.json` and `results.csv` (main measurements)
- `<image>_width_profile.csv` (scratch width along the image)
- `<image>_cells.csv` (detected cell candidates)
- `<image>_roi_on_original.png` (original image + ROI box)
- `<image>_roi_on_original_cells.png` (original image + ROI box + detections in red)
- `debug/` (intermediary masks and overlays)

### Understanding the debug images
The most commonly used debug outputs are:
- `*_06_wound_overlay.png`: the detected wound region (red overlay)
- `*_09_width_and_roi_overlay.png`: rotated image with width samples (blue lines) and ROI (yellow square)
- `*_10_cells_overlay.png`: rotated image with ROI (yellow square) and detected cells (green)

In `*_10_cells_overlay.png`:
- Each **green dot** is the **center** of a detected cell candidate.
- The **green circle** is the estimated blob size (approximate cell radius).

There is also `*_08b_cell_likelihood.png`, which is the image the cell detector actually searches for blobs.
If this image does not clearly highlight cells, the detector will miss them.

The final per-run image `<image>_roi_on_original_cells.png` shows the ROI drawn on the original (unrotated) image with detected cells marked in **red**.

## Physical size (important)
By default, the tool assumes your image field-of-view is:
- width = **3.79 inches**
- height = **2.84 inches**

If your microscope/export swaps these, you can override:
```bash
python analyze_image.py <image> --fov-width-in 2.84 --fov-height-in 3.79
```

## Common adjustments
If the scratch mask or cell counting looks off, try:
- `--bg-radius` (illumination correction scale)
- `--thr-window` / `--thr-k` (scratch segmentation)
- `--log-sigma-min` / `--log-sigma-max` and `--blob-threshold-rel` (cell detection)

For JPEG inputs specifically, these can help:
- `--jpeg-denoise-h` (increase slightly to reduce block artifacts)
- `--blackhat-radius` and `--likelihood-blend` (helps ring-like brightfield borders)
- `--blob-overlap` (lower can reduce duplicate counts)

Example:
```bash
python analyze_image.py <image> --outdir outputs \
  --bg-radius 150 --thr-window 61 --thr-k 0.15 \
  --log-sigma-min 2 --log-sigma-max 7 --blob-threshold-rel 0.12
```

## Notes / limitations
- Brightfield cell counting is heuristic (cells are not fluorescently labeled). Expect to tune parameters for new microscopes, magnifications, or lighting.
- The scratch is assumed to be **roughly horizontal** (never vertical). The tool automatically corrects small angle differences.
