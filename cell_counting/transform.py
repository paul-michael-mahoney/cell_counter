from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class RotationResult:
    image: np.ndarray
    matrix: np.ndarray


def rotate_image_float01(img: np.ndarray, angle_deg: float, border_value: float = 1.0) -> RotationResult:
    """Rotate a float image in [0,1] around its center."""

    h, w = img.shape[:2]
    center = (w / 2.0, h / 2.0)
    m = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    rotated = cv2.warpAffine(
        img,
        m,
        dsize=(w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=float(border_value),
    )
    return RotationResult(image=rotated, matrix=m)


def rotate_mask(mask: np.ndarray, angle_deg: float) -> RotationResult:
    """Rotate a boolean mask around its center (nearest-neighbor)."""

    h, w = mask.shape[:2]
    center = (w / 2.0, h / 2.0)
    m = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    rotated = cv2.warpAffine(
        mask.astype(np.uint8) * 255,
        m,
        dsize=(w, h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return RotationResult(image=(rotated > 127), matrix=m)
