from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from cell_counting.candidates import CellDetectionParams
from cell_counting.cells import detect_cells
from cell_counting.io import save_u8, to_u8
from cell_counting.preprocess import PreprocessParams, preprocess_image
from cell_counting.scratch import ScratchSegmentationParams, estimate_wound_angle_deg, segment_wound
from cell_counting.transform import rotate_image_float01, rotate_mask
from cell_counting.viz import draw_cross_sections, draw_polygon, draw_square, overlay_mask


@dataclass(frozen=True)
class MeasurementParams:
    fov_width_in: float = 3.79
    fov_height_in: float = 2.84
    roi_size_in: float = 0.86
    trim_ends_frac: float = 0.03
    sample_step_px: int = 5


@dataclass(frozen=True)
class AnalysisResult:
    input_stem: str
    image_width_px: int
    image_height_px: int
    fov_width_in: float
    fov_height_in: float
    pixels_per_in_x: float
    pixels_per_in_y: float
    pixels_per_in_used: float
    scratch_angle_deg: float
    scratch_width_in_mean: float
    scratch_width_in_median: float
    scratch_width_px_mean: float
    scratch_width_px_median: float
    roi_size_in: float
    roi_size_px: int
    cells_in_roi: int


def _pixels_per_inch(width_px: int, height_px: int, fov_width_in: float, fov_height_in: float) -> tuple[float, float, float]:
    ppi_x = float(width_px) / float(fov_width_in)
    ppi_y = float(height_px) / float(fov_height_in)
    ppi = 0.5 * (ppi_x + ppi_y)
    return ppi_x, ppi_y, ppi


def _measure_width_profile(wound_mask: np.ndarray, trim_ends_frac: float, sample_step: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, w = wound_mask.shape
    trim = int(max(0, min(w // 2 - 1, round(float(trim_ends_frac) * w))))
    xs = np.arange(trim, w - trim, max(1, int(sample_step)))

    ymins = np.full(xs.shape, np.nan, dtype=np.float64)
    ymaxs = np.full(xs.shape, np.nan, dtype=np.float64)

    for i, x in enumerate(xs):
        col = wound_mask[:, int(x)]
        ys = np.flatnonzero(col)
        if ys.size == 0:
            continue
        ymins[i] = float(ys.min())
        ymaxs[i] = float(ys.max())

    return xs, ymins, ymaxs


def _square_roi_bounds(h: int, w: int, side_px: int) -> tuple[int, int, int, int]:
    cx = (w - 1) / 2.0
    cy = (h - 1) / 2.0
    half = side_px / 2.0
    x0 = int(np.floor(cx - half))
    x1 = int(np.ceil(cx + half))
    y0 = int(np.floor(cy - half))
    y1 = int(np.ceil(cy + half))
    x0 = max(0, x0)
    y0 = max(0, y0)
    x1 = min(w - 1, x1)
    y1 = min(h - 1, y1)
    return x0, y0, x1, y1


def analyze_wound_assay(
    gray_u8: np.ndarray,
    *,
    input_stem: str,
    outdir: Path,
    debug_outdir: Path,
    preprocess: PreprocessParams,
    scratch: ScratchSegmentationParams,
    measurements: MeasurementParams,
    cells: CellDetectionParams,
    save_intermediates: bool,
) -> AnalysisResult:
    h, w = gray_u8.shape

    ppi_x, ppi_y, ppi_used = _pixels_per_inch(w, h, measurements.fov_width_in, measurements.fov_height_in)

    pre = preprocess_image(gray_u8, preprocess)
    seg = segment_wound(pre["enhanced"], scratch)

    wound_mask = seg["wound_mask_largest"]
    angle = estimate_wound_angle_deg(wound_mask)

    # Align scratch horizontally (rotate by -angle)
    rot_img_res = rotate_image_float01(pre["enhanced"], angle_deg=-angle, border_value=1.0)
    rot_img = rot_img_res.image
    rot_wound_res = rotate_mask(wound_mask, angle_deg=-angle)
    rot_wound = rot_wound_res.image

    inv_rot_mat = cv2.invertAffineTransform(rot_img_res.matrix)

    # Width profile
    xs, ymins, ymaxs = _measure_width_profile(rot_wound, measurements.trim_ends_frac, measurements.sample_step_px)
    widths_px = (ymaxs - ymins + 1.0)
    widths_px = widths_px[np.isfinite(widths_px)]

    if widths_px.size == 0:
        width_px_mean = 0.0
        width_px_median = 0.0
    else:
        width_px_mean = float(np.mean(widths_px))
        width_px_median = float(np.median(widths_px))

    width_in_mean = width_px_mean / ppi_used if ppi_used > 1e-8 else 0.0
    width_in_median = width_px_median / ppi_used if ppi_used > 1e-8 else 0.0

    # ROI square (aligned with scratch axes in rotated space)
    side_px = int(round(float(measurements.roi_size_in) * ppi_used))
    side_px = max(2, side_px)
    x0, y0, x1, y1 = _square_roi_bounds(h, w, side_px)

    detections, cell_likelihood = detect_cells(rot_img, (x0, y0, x1, y1), cells)

    # Create an output image in ORIGINAL image space: ROI polygon + red detections
    base_bgr = cv2.cvtColor(gray_u8, cv2.COLOR_GRAY2BGR)
    roi_corners_rot = np.array(
        [
            [x0, y0],
            [x1, y0],
            [x1, y1],
            [x0, y1],
        ],
        dtype=np.float32,
    )
    ones = np.ones((roi_corners_rot.shape[0], 1), dtype=np.float32)
    pts_h = np.hstack([roi_corners_rot.astype(np.float32), ones])  # (N,3)
    roi_corners_orig = (inv_rot_mat @ pts_h.T).T  # (N,2)

    roi_on_original_no_markers = draw_polygon(
        base_bgr, roi_corners_orig, color_bgr=(0, 255, 255), thickness=2
    )
    cv2.imwrite(str(outdir / f"{input_stem}_roi_on_original.png"), roi_on_original_no_markers)

    roi_on_original_with_cells = roi_on_original_no_markers.copy()

    # Red markers for detected cells (detections are already ROI-filtered)
    for d in detections:
        pt_h = np.array([d.x, d.y, 1.0], dtype=np.float32)
        x_o, y_o = (inv_rot_mat @ pt_h).tolist()
        cv2.circle(roi_on_original_with_cells, (int(round(x_o)), int(round(y_o))), 3, (0, 0, 255), -1)

    cv2.imwrite(str(outdir / f"{input_stem}_roi_on_original_cells.png"), roi_on_original_with_cells)

    # Save outputs
    if save_intermediates:
        base = input_stem
        save_u8(debug_outdir / f"{base}_01_gray.png", gray_u8)
        save_u8(debug_outdir / f"{base}_02_corrected.png", to_u8(pre["corrected"]))
        save_u8(debug_outdir / f"{base}_03_enhanced.png", to_u8(pre["enhanced"]))

        save_u8(debug_outdir / f"{base}_04_tissue_mask.png", seg["tissue_mask"].astype(np.uint8) * 255)
        save_u8(debug_outdir / f"{base}_05_wound_mask.png", seg["wound_mask_largest"].astype(np.uint8) * 255)

        wound_overlay = overlay_mask(gray_u8, seg["wound_mask_largest"], color_bgr=(0, 0, 255), alpha=0.35)
        cv2.imwrite(str(debug_outdir / f"{base}_06_wound_overlay.png"), wound_overlay)

        cv2.imwrite(str(debug_outdir / f"{base}_07_rotated.png"), to_u8(rot_img))
        save_u8(debug_outdir / f"{base}_08_rotated_wound_mask.png", rot_wound.astype(np.uint8) * 255)

        save_u8(debug_outdir / f"{base}_08b_cell_likelihood.png", to_u8(cell_likelihood))

        rot_bgr = cv2.cvtColor(to_u8(rot_img), cv2.COLOR_GRAY2BGR)
        width_overlay = draw_cross_sections(rot_bgr, xs, ymins, ymaxs, color_bgr=(255, 0, 0))
        width_overlay = draw_square(width_overlay, x0, y0, x1, y1, color_bgr=(0, 255, 255), thickness=2)
        cv2.imwrite(str(debug_outdir / f"{base}_09_width_and_roi_overlay.png"), width_overlay)

        cells_overlay = draw_square(rot_bgr, x0, y0, x1, y1, color_bgr=(0, 255, 255), thickness=2)
        for d in detections:
            cv2.circle(cells_overlay, (int(round(d.x)), int(round(d.y))), int(max(2, round(d.radius))), (0, 255, 0), 1)
            cv2.circle(cells_overlay, (int(round(d.x)), int(round(d.y))), 2, (0, 255, 0), -1)
        cv2.imwrite(str(debug_outdir / f"{base}_10_cells_overlay.png"), cells_overlay)

    # Export CSV artifacts (always)
    profile_path = outdir / f"{input_stem}_width_profile.csv"
    with profile_path.open("w", encoding="utf-8") as f:
        f.write("x_px,y_min_px,y_max_px,width_px\n")
        for x, y_min, y_max in zip(xs, ymins, ymaxs):
            if np.isnan(y_min) or np.isnan(y_max):
                continue
            f.write(f"{int(x)},{int(y_min)},{int(y_max)},{int(y_max - y_min + 1)}\n")

    cells_path = outdir / f"{input_stem}_cells.csv"
    with cells_path.open("w", encoding="utf-8") as f:
        f.write("x_px,y_px,radius_px,score\n")
        for d in detections:
            f.write(f"{d.x:.3f},{d.y:.3f},{d.radius:.3f},{d.score:.6f}\n")

    return AnalysisResult(
        input_stem=input_stem,
        image_width_px=w,
        image_height_px=h,
        fov_width_in=float(measurements.fov_width_in),
        fov_height_in=float(measurements.fov_height_in),
        pixels_per_in_x=float(ppi_x),
        pixels_per_in_y=float(ppi_y),
        pixels_per_in_used=float(ppi_used),
        scratch_angle_deg=float(angle),
        scratch_width_in_mean=float(width_in_mean),
        scratch_width_in_median=float(width_in_median),
        scratch_width_px_mean=float(width_px_mean),
        scratch_width_px_median=float(width_px_median),
        roi_size_in=float(measurements.roi_size_in),
        roi_size_px=int(side_px),
        cells_in_roi=int(len(detections)),
    )
