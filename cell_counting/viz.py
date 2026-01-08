from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from cell_counting.io import save_u8, to_u8


def overlay_mask(gray_u8: np.ndarray, mask: np.ndarray, color_bgr=(0, 0, 255), alpha: float = 0.4) -> np.ndarray:
    base = cv2.cvtColor(gray_u8, cv2.COLOR_GRAY2BGR)
    overlay = base.copy()
    overlay[mask.astype(bool)] = color_bgr
    out = cv2.addWeighted(overlay, float(alpha), base, 1.0 - float(alpha), 0)
    return out


def draw_square(img_bgr: np.ndarray, x0: int, y0: int, x1: int, y1: int, color_bgr=(0, 255, 255), thickness: int = 2) -> np.ndarray:
    out = img_bgr.copy()
    cv2.rectangle(out, (x0, y0), (x1, y1), color_bgr, int(thickness))
    return out


def draw_polygon(img_bgr: np.ndarray, points_xy: np.ndarray, color_bgr=(0, 255, 255), thickness: int = 2) -> np.ndarray:
    """Draw a closed polygon.

    Args:
        points_xy: array-like of shape (N, 2) in x,y order.
    """

    pts = np.asarray(points_xy, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] < 2:
        return img_bgr

    pts_int = np.round(pts).astype(np.int32).reshape((-1, 1, 2))
    out = img_bgr.copy()
    cv2.polylines(out, [pts_int], isClosed=True, color=color_bgr, thickness=int(thickness))
    return out


def draw_cross_sections(img_bgr: np.ndarray, xs: np.ndarray, ymins: np.ndarray, ymaxs: np.ndarray, color_bgr=(255, 0, 0)) -> np.ndarray:
    out = img_bgr.copy()
    for x, y0, y1 in zip(xs, ymins, ymaxs):
        if np.isnan(y0) or np.isnan(y1):
            continue
        cv2.line(out, (int(x), int(y0)), (int(x), int(y1)), color_bgr, 1)
    return out


def save_float01_png(path: Path, img_float01: np.ndarray) -> None:
    save_u8(path, to_u8(img_float01))
