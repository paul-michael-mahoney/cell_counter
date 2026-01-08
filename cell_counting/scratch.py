from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from skimage.filters import threshold_sauvola
from skimage.measure import label, regionprops
from skimage.morphology import closing, opening, remove_small_holes, remove_small_objects, disk


@dataclass(frozen=True)
class ScratchSegmentationParams:
    thr_window_px: int = 61
    thr_k: float = 0.2
    close_radius_px: int = 7
    open_radius_px: int = 3
    min_wound_area_frac: float = 0.005


def segment_wound(enhanced_float01: np.ndarray, p: ScratchSegmentationParams) -> dict[str, np.ndarray]:
    """Segment tissue and wound masks.

    Tissue is assumed darker than the background (brightfield).
    """

    window = int(p.thr_window_px)
    if window < 3:
        window = 3
    if window % 2 == 0:
        window += 1

    thresh = threshold_sauvola(enhanced_float01, window_size=window, k=float(p.thr_k))
    tissue = enhanced_float01 < thresh

    # Clean tissue mask
    area = tissue.size
    min_obj = max(64, int(0.0005 * area))
    # scikit-image 0.26+ deprecates min_size/area_threshold in favor of max_size.
    # The new threshold removes objects/holes smaller than OR EQUAL to the value,
    # while the old parameters removed only strictly smaller; subtract 1 to keep
    # behavior consistent.
    try:
        tissue = remove_small_objects(tissue, max_size=max(0, int(min_obj) - 1))
    except TypeError:
        tissue = remove_small_objects(tissue, min_size=min_obj)

    hole_thr = max(64, int(0.0005 * area))
    try:
        tissue = remove_small_holes(tissue, max_size=max(0, int(hole_thr) - 1))
    except TypeError:
        tissue = remove_small_holes(tissue, area_threshold=hole_thr)

    # Morphology to smooth
    if p.close_radius_px > 0:
        tissue = closing(tissue, disk(int(p.close_radius_px)))
    if p.open_radius_px > 0:
        tissue = opening(tissue, disk(int(p.open_radius_px)))

    wound = ~tissue

    # Select largest wound component (scratch) with a minimum size
    wound_labeled = label(wound)
    props = regionprops(wound_labeled)
    if not props:
        return {
            "tissue_mask": tissue.astype(bool),
            "wound_mask": np.zeros_like(tissue, dtype=bool),
            "wound_mask_largest": np.zeros_like(tissue, dtype=bool),
        }

    min_wound_area = max(128, int(float(p.min_wound_area_frac) * area))

    valid = [r for r in props if r.area >= min_wound_area]
    if not valid:
        valid = props

    largest = max(valid, key=lambda r: r.area)
    wound_largest = wound_labeled == largest.label

    return {
        "tissue_mask": tissue.astype(bool),
        "wound_mask": wound.astype(bool),
        "wound_mask_largest": wound_largest.astype(bool),
    }


def estimate_wound_angle_deg(wound_mask: np.ndarray) -> float:
    """Estimate wound axis angle (degrees) via PCA on wound pixels.

    Returns angle in degrees where 0 means horizontal.
    """

    ys, xs = np.nonzero(wound_mask)
    if len(xs) < 50:
        return 0.0

    x = xs.astype(np.float64)
    y = ys.astype(np.float64)

    x = x - x.mean()
    y = y - y.mean()

    cov = np.cov(np.vstack([x, y]))
    vals, vecs = np.linalg.eigh(cov)
    principal = vecs[:, int(np.argmax(vals))]

    angle = float(np.degrees(np.arctan2(principal[1], principal[0])))

    # Normalize to [-90, 90]
    while angle <= -90.0:
        angle += 180.0
    while angle > 90.0:
        angle -= 180.0

    return angle
