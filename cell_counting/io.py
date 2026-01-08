from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def load_grayscale(path: Path) -> np.ndarray:
    """Load an image as 8-bit grayscale numpy array (H, W).

    Raises:
        FileNotFoundError: if the file does not exist.
        ValueError: if the image cannot be read.
    """

    if not path.exists():
        raise FileNotFoundError(str(path))

    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Could not read image: {path}")

    return img


def save_u8(path: Path, img_u8: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(path), img_u8)
    if not ok:
        raise ValueError(f"Failed to write image: {path}")


def to_u8(img_float01: np.ndarray) -> np.ndarray:
    img = np.clip(img_float01, 0.0, 1.0)
    return (img * 255.0 + 0.5).astype(np.uint8)
