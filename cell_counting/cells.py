from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from skimage.feature import blob_log

from cell_counting.candidates import CellDetectionParams


@dataclass(frozen=True)
class CellDetection:
    x: float
    y: float
    radius: float
    score: float


def _nms_min_distance(detections: list[CellDetection], min_distance_px: float) -> list[CellDetection]:
    if not detections:
        return []

    min_d2 = float(min_distance_px) ** 2
    kept: list[CellDetection] = []

    # Keep strongest scores first
    for det in sorted(detections, key=lambda d: d.score, reverse=True):
        ok = True
        for k in kept:
            dx = det.x - k.x
            dy = det.y - k.y
            if dx * dx + dy * dy < min_d2:
                ok = False
                break
        if ok:
            kept.append(det)

    return kept


def _circle_intersects_rect(cx: float, cy: float, r: float, x0: float, y0: float, x1: float, y1: float) -> bool:
    """Return True if circle intersects rectangle (inclusive borders)."""

    nearest_x = min(max(cx, x0), x1)
    nearest_y = min(max(cy, y0), y1)
    dx = cx - nearest_x
    dy = cy - nearest_y
    return (dx * dx + dy * dy) <= (r * r)


def _robust_threshold_from_roi(roi: np.ndarray, rel: float) -> float:
    """Compute an absolute threshold from ROI statistics.

    Uses median and p99 to avoid a single artifact dominating the scale.
    """

    if roi.size == 0:
        return 0.0
    p50 = float(np.quantile(roi, 0.50))
    p99 = float(np.quantile(roi, 0.99))
    span = max(1e-8, p99 - p50)
    thr = p50 + float(rel) * span
    return float(np.clip(thr, 0.0, 1.0))


def _dedupe_by_distance_and_radius(detections: list[CellDetection], min_distance_px: float) -> list[CellDetection]:
    """Deduplicate detections that are likely the same cell.

    Suppresses a candidate if it is close to a kept candidate, where the suppression
    radius adapts to the blob sizes.
    """

    if not detections:
        return []

    kept: list[CellDetection] = []
    for det in sorted(detections, key=lambda d: d.score, reverse=True):
        keep = True
        for k in kept:
            dx = det.x - k.x
            dy = det.y - k.y
            dist2 = dx * dx + dy * dy
            merge_dist = max(float(min_distance_px), 0.5 * (det.radius + k.radius))
            if dist2 < merge_dist * merge_dist:
                keep = False
                break
        if keep:
            kept.append(det)

    return kept


def compute_cell_likelihood(rot_img_float01: np.ndarray, roi_bounds: tuple[int, int, int, int], p: CellDetectionParams) -> np.ndarray:
    """Compute a cell-likelihood image in [0,1].

    Designed for brightfield cells that often appear as dark ring-like borders on a
    bright background. Handles JPEG artifacts by denoising.
    """

    x0, y0, x1, y1 = roi_bounds
    x0 = max(0, int(x0))
    y0 = max(0, int(y0))
    x1 = min(rot_img_float01.shape[1] - 1, int(x1))
    y1 = min(rot_img_float01.shape[0] - 1, int(y1))

    img_u8 = np.clip(rot_img_float01 * 255.0 + 0.5, 0, 255).astype(np.uint8)

    # Reduce JPEG block artifacts and high-frequency noise
    h = int(getattr(p, "jpeg_denoise_h", 0))
    if h > 0:
        img_u8 = cv2.fastNlMeansDenoising(img_u8, None, h=h, templateWindowSize=7, searchWindowSize=21)

    img = img_u8.astype(np.float32) / 255.0
    inv = 1.0 - img

    # Black-hat emphasizes dark borders/rims typical of brightfield cells
    bh_r = int(getattr(p, "blackhat_radius_px", 0))
    if bh_r > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * bh_r + 1, 2 * bh_r + 1))
        blackhat_u8 = cv2.morphologyEx(img_u8, cv2.MORPH_BLACKHAT, k)
        blackhat = blackhat_u8.astype(np.float32) / 255.0
    else:
        blackhat = np.zeros_like(img, dtype=np.float32)

    # Normalize blackhat robustly within ROI so it contributes consistently
    roi_bh = blackhat[y0 : y1 + 1, x0 : x1 + 1]
    bh_p50 = float(np.quantile(roi_bh, 0.50)) if roi_bh.size else 0.0
    bh_p99 = float(np.quantile(roi_bh, 0.99)) if roi_bh.size else 1.0
    bh_span = max(1e-8, bh_p99 - bh_p50)
    blackhat_n = np.clip((blackhat - bh_p50) / bh_span, 0.0, 1.0)

    blend = float(np.clip(getattr(p, "likelihood_blend", 0.6), 0.0, 1.0))
    likelihood = blend * blackhat_n + (1.0 - blend) * inv

    sigma = float(getattr(p, "cell_smooth_sigma_px", 0.0))
    if sigma > 0.0:
        likelihood = cv2.GaussianBlur(likelihood, ksize=(0, 0), sigmaX=sigma, sigmaY=sigma)

    return np.clip(likelihood, 0.0, 1.0)


def detect_cells(rot_img_float01: np.ndarray, roi_bounds: tuple[int, int, int, int], p: CellDetectionParams) -> tuple[list[CellDetection], np.ndarray]:
    """Detect cells within ROI.

    Returns (detections, likelihood_image_float01).
    """

    x0, y0, x1, y1 = roi_bounds
    x0 = max(0, int(x0))
    y0 = max(0, int(y0))
    x1 = min(rot_img_float01.shape[1] - 1, int(x1))
    y1 = min(rot_img_float01.shape[0] - 1, int(y1))

    likelihood = compute_cell_likelihood(rot_img_float01, (x0, y0, x1, y1), p)

    roi = likelihood[y0 : y1 + 1, x0 : x1 + 1]
    if roi.size == 0:
        return [], likelihood

    thr = _robust_threshold_from_roi(roi, float(p.blob_threshold_rel))
    overlap = float(np.clip(getattr(p, "blob_overlap", 0.2), 0.0, 1.0))

    blobs = blob_log(
        roi,
        min_sigma=float(p.log_sigma_min),
        max_sigma=float(p.log_sigma_max),
        num_sigma=int(p.log_num_sigma),
        threshold=float(thr),
        overlap=overlap,
    )

    # blob_log returns (y, x, sigma). radius ~= sqrt(2)*sigma
    detections: list[CellDetection] = []
    for by, bx, sigma in blobs:
        y = float(by) + y0
        x = float(bx) + x0
        r = float(np.sqrt(2.0) * sigma)
        score = float(likelihood[int(round(y)), int(round(x))])
        detections.append(CellDetection(x=x, y=y, radius=r, score=score))

    detections = _dedupe_by_distance_and_radius(detections, p.min_distance_px)

    # Keep detections that intersect the ROI square (counts cells that touch the border)
    kept = [
        d
        for d in detections
        if _circle_intersects_rect(d.x, d.y, d.radius, float(x0), float(y0), float(x1), float(y1))
    ]

    return kept, likelihood
