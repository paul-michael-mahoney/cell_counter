from __future__ import annotations

from dataclasses import dataclass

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


def detect_cells_log(inv_float01: np.ndarray, roi_bounds: tuple[int, int, int, int], p: CellDetectionParams) -> list[CellDetection]:
    """Detect cells as blobs in an inverted brightfield image (cells become brighter).

    Args:
        inv_float01: rotated, inverted image in [0,1]
        roi_bounds: (x0, y0, x1, y1) inclusive pixel bounds
    """

    x0, y0, x1, y1 = roi_bounds
    x0 = max(0, int(x0))
    y0 = max(0, int(y0))
    x1 = min(inv_float01.shape[1] - 1, int(x1))
    y1 = min(inv_float01.shape[0] - 1, int(y1))

    roi = inv_float01[y0 : y1 + 1, x0 : x1 + 1]
    if roi.size == 0:
        return []

    thr = float(p.blob_threshold_rel) * float(roi.max() if roi.max() > 1e-8 else 1.0)

    blobs = blob_log(
        roi,
        min_sigma=float(p.log_sigma_min),
        max_sigma=float(p.log_sigma_max),
        num_sigma=int(p.log_num_sigma),
        threshold=thr,
        overlap=0.5,
    )

    # blob_log returns (y, x, sigma). radius ~= sqrt(2)*sigma
    detections: list[CellDetection] = []
    for by, bx, sigma in blobs:
        y = float(by) + y0
        x = float(bx) + x0
        r = float(np.sqrt(2.0) * sigma)
        score = float(inv_float01[int(round(y)), int(round(x))])
        detections.append(CellDetection(x=x, y=y, radius=r, score=score))

    detections = _nms_min_distance(detections, p.min_distance_px)

    # Keep detections that intersect the ROI square (counts cells that touch the border)
    kept = [
        d
        for d in detections
        if _circle_intersects_rect(d.x, d.y, d.radius, float(x0), float(y0), float(x1), float(y1))
    ]

    return kept
