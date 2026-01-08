from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CellDetectionParams:
    log_sigma_min: float = 2.0
    log_sigma_max: float = 7.0
    log_num_sigma: int = 10
    blob_threshold_rel: float = 0.12
    min_distance_px: float = 8.0
