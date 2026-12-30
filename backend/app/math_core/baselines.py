"""Baseline image processing methods for comparison (TV3)."""

from __future__ import annotations

import numpy as np


def _median_filter_2d(channel: np.ndarray, kernel_size: int) -> np.ndarray:
    """Vectorized 2D sliding-window median filter using pure NumPy."""
    pad = kernel_size // 2
    padded = np.pad(channel, ((pad, pad), (pad, pad)), mode="reflect")
    windows = np.lib.stride_tricks.sliding_window_view(padded, (kernel_size, kernel_size))
    return np.median(windows, axis=(-2, -1))


def median_filter(img: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Apply a 2D median filter to grayscale (H, W) or color (H, W, C) image."""
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError("kernel_size must be a positive odd integer (e.g. 3, 5, 7).")

    arr = np.asarray(img, dtype=np.float64)
    if arr.ndim == 2:
        out = _median_filter_2d(arr, kernel_size)
    elif arr.ndim == 3:
        out = np.stack(
            [_median_filter_2d(arr[:, :, c], kernel_size) for c in range(arr.shape[2])],
            axis=-1,
        )
    else:
        raise ValueError("Input image must be 2D or 3D.")
    return np.clip(np.round(out), 0, 255).astype(np.uint8)
