from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class PreprocessParams:
    bg_radius_px: int = 150
    denoise: str = "median"  # median|bilateral|none
    denoise_k: int = 3
    clahe: bool = True
    clahe_clip: float = 2.0
    clahe_tile: int = 8


def _odd_ksize(k: int) -> int:
    k = int(k)
    if k <= 1:
        return 1
    return k if (k % 2 == 1) else (k + 1)


def preprocess_image(gray_u8: np.ndarray, p: PreprocessParams) -> dict[str, np.ndarray]:
    """Preprocess grayscale brightfield image.

    Returns a dict with intermediate float images in [0, 1].
    """

    gray = gray_u8.astype(np.float32) / 255.0

    # Estimate smooth background illumination
    # Use a large Gaussian blur, tuned by bg_radius_px.
    sigma = max(1.0, float(p.bg_radius_px) / 3.0)
    bg = cv2.GaussianBlur(gray, ksize=(0, 0), sigmaX=sigma, sigmaY=sigma)

    # Subtractive correction then rescale
    corr = gray - bg
    corr = corr - float(corr.min())
    denom = float(corr.max())
    if denom > 1e-8:
        corr = corr / denom
    else:
        corr = np.zeros_like(corr)

    # Denoise (light touch)
    denoised = corr
    if p.denoise == "median":
        k = _odd_ksize(p.denoise_k)
        if k >= 3:
            denoised = cv2.medianBlur((corr * 255.0).astype(np.uint8), k)
            denoised = denoised.astype(np.float32) / 255.0
    elif p.denoise == "bilateral":
        # bilateral wants uint8
        k = max(3, _odd_ksize(p.denoise_k))
        tmp = (corr * 255.0).astype(np.uint8)
        den = cv2.bilateralFilter(tmp, d=k, sigmaColor=50, sigmaSpace=50)
        denoised = den.astype(np.float32) / 255.0

    # Contrast enhancement
    enhanced = denoised
    if p.clahe:
        tile = max(2, int(p.clahe_tile))
        clahe = cv2.createCLAHE(clipLimit=float(p.clahe_clip), tileGridSize=(tile, tile))
        tmp = (denoised * 255.0).astype(np.uint8)
        enhanced = clahe.apply(tmp).astype(np.float32) / 255.0

    return {
        "gray": gray,
        "background": bg,
        "corrected": corr,
        "enhanced": enhanced,
    }
