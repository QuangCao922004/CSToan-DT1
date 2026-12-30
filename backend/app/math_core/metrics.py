"""Image quality and compression metrics implemented cleanly in NumPy."""

from __future__ import annotations

import numpy as np


def mse(original: np.ndarray, approx: np.ndarray) -> float:
    """Mean Squared Error between two images."""
    a = np.asarray(original, dtype=np.float64)
    b = np.asarray(approx, dtype=np.float64)
    return float(np.mean((a - b) ** 2))


def psnr(original: np.ndarray, approx: np.ndarray, max_val: float = 255.0) -> float:
    """Peak Signal-to-Noise Ratio in dB."""
    err = mse(original, approx)
    if err <= 1e-12:
        return 100.0
    return float(10.0 * np.log10((max_val ** 2) / err))


def _gaussian_kernel_1d(size: int = 11, sigma: float = 1.5) -> np.ndarray:
    coords = np.arange(size, dtype=np.float64) - (size - 1) / 2.0
    g = np.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    return g / np.sum(g)


def _convolve_separable_2d(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """2D separable convolution with reflect padding using pure NumPy."""
    pad = len(kernel) // 2
    padded_h = np.pad(img, ((0, 0), (pad, pad)), mode="reflect")
    # Horizontal pass
    temp = np.zeros_like(img, dtype=np.float64)
    for i, w in enumerate(kernel):
        temp += w * padded_h[:, i : i + img.shape[1]]

    # Vertical pass
    padded_v = np.pad(temp, ((pad, pad), (0, 0)), mode="reflect")
    out = np.zeros_like(img, dtype=np.float64)
    for i, w in enumerate(kernel):
        out += w * padded_v[i : i + img.shape[0], :]
    return out


def _ssim_2d(
    img1: np.ndarray,
    img2: np.ndarray,
    max_val: float = 255.0,
    win_size: int = 11,
    sigma: float = 1.5,
) -> float:
    """Wang et al. (2004) Structural Similarity Index for a single 2D channel."""
    x = np.asarray(img1, dtype=np.float64)
    y = np.asarray(img2, dtype=np.float64)

    eff_win = min(win_size, x.shape[0], x.shape[1])
    if eff_win % 2 == 0:
        eff_win = max(1, eff_win - 1)
    kernel = _gaussian_kernel_1d(eff_win, sigma)

    mu_x = _convolve_separable_2d(x, kernel)
    mu_y = _convolve_separable_2d(y, kernel)

    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x2 = np.maximum(_convolve_separable_2d(x * x, kernel) - mu_x2, 0.0)
    sigma_y2 = np.maximum(_convolve_separable_2d(y * y, kernel) - mu_y2, 0.0)
    sigma_xy = _convolve_separable_2d(x * y, kernel) - mu_xy

    c1 = (0.01 * max_val) ** 2
    c2 = (0.03 * max_val) ** 2

    num = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
    den = (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)
    ssim_map = num / np.maximum(den, 1e-12)
    return float(np.mean(ssim_map))


def ssim(original: np.ndarray, approx: np.ndarray, max_val: float = 255.0) -> float:
    """Compute SSIM for grayscale (H, W) or color (H, W, C) images."""
    a = np.asarray(original, dtype=np.float64)
    b = np.asarray(approx, dtype=np.float64)
    if a.ndim == 2:
        return _ssim_2d(a, b, max_val=max_val)
    if a.ndim == 3:
        scores = [_ssim_2d(a[:, :, c], b[:, :, c], max_val=max_val) for c in range(a.shape[2])]
        return float(np.mean(scores))
    raise ValueError("Images must be 2D or 3D arrays.")


def energy_retention(singular_values: np.ndarray, k: int) -> float:
    """Fraction of squared Frobenius energy retained by the top-k singular values."""
    s = np.asarray(singular_values, dtype=np.float64)
    total = float(np.sum(s ** 2))
    if total <= 1e-15:
        return 1.0
    k = max(0, min(int(k), len(s)))
    return float(np.sum(s[:k] ** 2) / total)


def compression_ratio_full(
    height: int,
    width: int,
    k: int,
    channels: int = 1,
    bytes_per_pixel: int = 1,
    bytes_per_float: int = 4,
) -> dict[str, float]:
    """Compute parameter-count and byte-level compression ratios for full-image SVD.

    Full image stores:  channels * height * width  values.
    Rank-k SVD stores:  channels * k * (height + width + 1)  values.
    """
    orig_params = channels * height * width
    comp_params = channels * k * (height + width + 1)
    param_ratio = orig_params / max(comp_params, 1)

    orig_bytes = orig_params * bytes_per_pixel
    comp_bytes = comp_params * bytes_per_float
    byte_ratio = orig_bytes / max(comp_bytes, 1)

    return {
        "original_params": float(orig_params),
        "compressed_params": float(comp_params),
        "param_compression_ratio": float(param_ratio),
        "byte_compression_ratio_fp32": float(byte_ratio),
        "byte_compression_ratio_fp16": float(orig_bytes / max(comp_params * 2, 1)),
    }


def compression_ratio_block(
    height: int,
    width: int,
    block_size: int,
    k: int,
    channels: int = 1,
    bytes_per_pixel: int = 1,
    bytes_per_float: int = 4,
) -> dict[str, float]:
    """Compute compression ratios for block-based SVD."""
    n_blocks_h = int(np.ceil(height / block_size))
    n_blocks_w = int(np.ceil(width / block_size))
    total_blocks = n_blocks_h * n_blocks_w

    orig_params = channels * height * width
    comp_params = channels * total_blocks * k * (2 * block_size + 1)
    param_ratio = orig_params / max(comp_params, 1)

    orig_bytes = orig_params * bytes_per_pixel
    comp_bytes = comp_params * bytes_per_float
    byte_ratio = orig_bytes / max(comp_bytes, 1)

    return {
        "original_params": float(orig_params),
        "compressed_params": float(comp_params),
        "total_blocks": float(total_blocks),
        "param_compression_ratio": float(param_ratio),
        "byte_compression_ratio_fp32": float(byte_ratio),
        "byte_compression_ratio_fp16": float(orig_bytes / max(comp_params * 2, 1)),
    }
