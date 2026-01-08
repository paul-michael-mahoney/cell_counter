from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import cv2

from cell_counting.candidates import CellDetectionParams
from cell_counting.io import load_grayscale
from cell_counting.measurements import MeasurementParams, analyze_wound_assay
from cell_counting.preprocess import PreprocessParams
from cell_counting.scratch import ScratchSegmentationParams


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Analyze a 2D brightfield wound-healing (scratch) assay image: "
            "measure scratch width, draw centered square ROI aligned to scratch, "
            "and count cells within the ROI."
        )
    )

    parser.add_argument(
        "input_image",
        type=str,
        help="Path to an input image file (jpg/png/tif).",
    )
    parser.add_argument(
        "--outdir",
        type=str,
        default="outputs",
        help="Directory to write results and debug images (default: outputs).",
    )

    # Physical sizes
    parser.add_argument(
        "--fov-width-in",
        type=float,
        default=3.79,
        help="Field-of-view width in inches (default: 3.79).",
    )
    parser.add_argument(
        "--fov-height-in",
        type=float,
        default=2.84,
        help="Field-of-view height in inches (default: 2.84).",
    )
    parser.add_argument(
        "--roi-size-in",
        type=float,
        default=0.86,
        help="Square ROI side length in inches (default: 0.86).",
    )

    # Debug output
    parser.add_argument(
        "--save-intermediates",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Write intermediary images/masks (default: true).",
    )

    # Preprocess
    parser.add_argument(
        "--bg-radius",
        type=int,
        default=150,
        help="Background correction radius in pixels (default: 150).",
    )
    parser.add_argument(
        "--denoise",
        choices=["median", "bilateral", "none"],
        default="median",
        help="Denoising method (default: median).",
    )
    parser.add_argument(
        "--denoise-k",
        type=int,
        default=3,
        help="Denoise kernel size (odd int; default: 3).",
    )
    parser.add_argument(
        "--clahe",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply CLAHE contrast enhancement (default: true).",
    )
    parser.add_argument(
        "--clahe-clip",
        type=float,
        default=2.0,
        help="CLAHE clip limit (default: 2.0).",
    )
    parser.add_argument(
        "--clahe-tile",
        type=int,
        default=8,
        help="CLAHE tile grid size (default: 8).",
    )

    # Scratch segmentation
    parser.add_argument(
        "--thr-window",
        type=int,
        default=61,
        help="Sauvola window size in pixels (odd int; default: 61).",
    )
    parser.add_argument(
        "--thr-k",
        type=float,
        default=0.2,
        help="Sauvola k parameter (default: 0.2).",
    )
    parser.add_argument(
        "--min-wound-area-frac",
        type=float,
        default=0.005,
        help="Min wound component area as fraction of image area (default: 0.005).",
    )
    parser.add_argument(
        "--close-radius",
        type=int,
        default=7,
        help="Morphological closing radius in pixels (default: 7).",
    )
    parser.add_argument(
        "--open-radius",
        type=int,
        default=3,
        help="Morphological opening radius in pixels (default: 3).",
    )

    # Width measurement
    parser.add_argument(
        "--trim-ends-frac",
        type=float,
        default=0.03,
        help="Ignore this fraction on left/right edges for width stats (default: 0.03).",
    )
    parser.add_argument(
        "--sample-step",
        type=int,
        default=5,
        help="Column sampling step in pixels for width profile (default: 5).",
    )

    # Cell detection
    parser.add_argument(
        "--log-sigma-min",
        type=float,
        default=2.0,
        help="Min LoG sigma for blob detection (default: 2.0).",
    )
    parser.add_argument(
        "--log-sigma-max",
        type=float,
        default=7.0,
        help="Max LoG sigma for blob detection (default: 7.0).",
    )
    parser.add_argument(
        "--log-num-sigma",
        type=int,
        default=10,
        help="Number of sigma steps for blob detection (default: 10).",
    )
    parser.add_argument(
        "--blob-threshold-rel",
        type=float,
        default=0.12,
        help="Blob threshold as a fraction of ROI max intensity after inversion (default: 0.12).",
    )
    parser.add_argument(
        "--min-distance",
        type=float,
        default=8.0,
        help="Minimum distance between detections in pixels (default: 8.0).",
    )

    parser.add_argument(
        "--jpeg-denoise-h",
        type=int,
        default=7,
        help="Non-local means denoise strength for JPEG artifacts (0 disables; default: 7).",
    )
    parser.add_argument(
        "--blackhat-radius",
        type=int,
        default=12,
        help="Radius (px) for black-hat border enhancement in cell detection (0 disables; default: 12).",
    )
    parser.add_argument(
        "--likelihood-blend",
        type=float,
        default=0.6,
        help="Blend between border-enhancement and inverted intensity (0..1; default: 0.6).",
    )
    parser.add_argument(
        "--cell-smooth-sigma",
        type=float,
        default=1.0,
        help="Gaussian smoothing sigma (px) for cell likelihood (0 disables; default: 1.0).",
    )
    parser.add_argument(
        "--blob-overlap",
        type=float,
        default=0.2,
        help="Blob overlap threshold for suppressing duplicates (0..1; default: 0.2).",
    )

    return parser


def main() -> int:
    args = build_parser().parse_args()

    input_path = Path(args.input_image)
    base_outdir = Path(args.outdir)
    base_outdir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_outdir = base_outdir / f"{input_path.stem}_{timestamp}"
    debug_outdir = run_outdir / "debug"
    debug_outdir.mkdir(parents=True, exist_ok=True)

    gray = load_grayscale(input_path)

    preprocess_params = PreprocessParams(
        bg_radius_px=args.bg_radius,
        denoise=args.denoise,
        denoise_k=args.denoise_k,
        clahe=args.clahe,
        clahe_clip=args.clahe_clip,
        clahe_tile=args.clahe_tile,
    )

    scratch_params = ScratchSegmentationParams(
        thr_window_px=args.thr_window,
        thr_k=args.thr_k,
        close_radius_px=args.close_radius,
        open_radius_px=args.open_radius,
        min_wound_area_frac=args.min_wound_area_frac,
    )

    meas_params = MeasurementParams(
        fov_width_in=args.fov_width_in,
        fov_height_in=args.fov_height_in,
        roi_size_in=args.roi_size_in,
        trim_ends_frac=args.trim_ends_frac,
        sample_step_px=args.sample_step,
    )

    cell_params = CellDetectionParams(
        log_sigma_min=args.log_sigma_min,
        log_sigma_max=args.log_sigma_max,
        log_num_sigma=args.log_num_sigma,
        blob_threshold_rel=args.blob_threshold_rel,
        min_distance_px=args.min_distance,
        jpeg_denoise_h=args.jpeg_denoise_h,
        blackhat_radius_px=args.blackhat_radius,
        likelihood_blend=args.likelihood_blend,
        cell_smooth_sigma_px=args.cell_smooth_sigma,
        blob_overlap=args.blob_overlap,
    )

    result = analyze_wound_assay(
        gray,
        input_stem=input_path.stem,
        outdir=run_outdir,
        debug_outdir=debug_outdir,
        preprocess=preprocess_params,
        scratch=scratch_params,
        measurements=meas_params,
        cells=cell_params,
        save_intermediates=args.save_intermediates,
    )

    # Write primary results
    results_json = run_outdir / "results.json"
    with results_json.open("w", encoding="utf-8") as f:
        json.dump(asdict(result), f, indent=2)

    # Write a one-row CSV for easy spreadsheet use
    results_csv = run_outdir / "results.csv"
    keys = list(asdict(result).keys())
    values = [asdict(result)[k] for k in keys]
    with results_csv.open("w", encoding="utf-8") as f:
        f.write(",".join(keys) + "\n")
        f.write(",".join(str(v) for v in values) + "\n")

    # Also print a short summary
    print("Scratch width (in):")
    print(f"  mean:   {result.scratch_width_in_mean:.4f}")
    print(f"  median: {result.scratch_width_in_median:.4f}")
    print(f"Cells in ROI: {result.cells_in_roi}")
    print(f"Wrote outputs to: {run_outdir.resolve()}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
