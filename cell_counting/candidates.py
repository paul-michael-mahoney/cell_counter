from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CellDetectionParams:
    log_sigma_min: float = 2.0
    log_sigma_max: float = 7.0
    log_num_sigma: int = 10
    blob_threshold_rel: float = 0.12
    min_distance_px: float = 8.0

    # Robustness / quality improvements
    jpeg_denoise_h: int = 7
    blackhat_radius_px: int = 12
    likelihood_blend: float = 0.6
    cell_smooth_sigma_px: float = 1.0
    blob_overlap: float = 0.2
