"""Image compression via global and block-based SVD (TV2)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Literal

import numpy as np

from .metrics import (
    compression_ratio_block,
    compression_ratio_full,
    energy_retention,
    mse,
    psnr,
    ssim,
)
from .svd import SVDMethod, compute_svd, reconstruct_from_svd

ColorMode = Literal["grayscale", "rgb", "ycbcr"]


@dataclass
class CompressionResult:
    """Output of SVD image compression."""

    reconstructed: np.ndarray  # uint8, (H, W) or (H, W, 3)
    singular_values: list[float]  # primary/luminance channel singular values (up to available)
    k: int
    mode: str
    method: str
    block_size: int | None
    psnr: float
    ssim: float
    mse: float
    energy_retained: float
    compression_stats: dict[str, float]
    elapsed_ms: float


def rgb_to_grayscale(img: np.ndarray) -> np.ndarray:
    """Convert RGB (H, W, 3) to grayscale (H, W) using ITU-R BT.601 luma."""
    if img.ndim == 2:
        return img.astype(np.float64)
    arr = img.astype(np.float64)
    return 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]


def rgb_to_ycbcr(img: np.ndarray) -> np.ndarray:
    """Convert RGB [0, 255] to YCbCr [0, 255] (ITU-R BT.601)."""
    arr = img.astype(np.float64)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b
    return np.stack([y, cb, cr], axis=-1)


def ycbcr_to_rgb(img: np.ndarray) -> np.ndarray:
    """Convert YCbCr [0, 255] back to RGB [0, 255]."""
    arr = img.astype(np.float64)
    y, cb, cr = arr[:, :, 0], arr[:, :, 1] - 128.0, arr[:, :, 2] - 128.0
    r = y + 1.402 * cr
    g = y - 0.344136 * cb - 0.714136 * cr
    b = y + 1.772 * cb
    return np.clip(np.stack([r, g, b], axis=-1), 0.0, 255.0)


def compress_matrix(
    A: np.ndarray,
    k: int,
    method: SVDMethod = "power",
) -> tuple[np.ndarray, np.ndarray]:
    """Compress a 2D matrix to rank k and return (approx, singular_values)."""
    res = compute_svd(A, k=k, method=method)
    approx = reconstruct_from_svd(res.U, res.s, res.Vt, k=k)
    return approx, res.s


def compress_image(
    img: np.ndarray,
    k: int,
    mode: ColorMode = "rgb",
    method: SVDMethod = "power",
) -> CompressionResult:
    """Compress a grayscale or color image using full-frame SVD."""
    t0 = time.perf_counter()
    arr = np.asarray(img, dtype=np.float64)

    if mode == "grayscale" or arr.ndim == 2:
        gray = rgb_to_grayscale(arr)
        h, w = gray.shape
        k_eff = max(1, min(int(k), min(h, w)))
        approx, s_k = compress_matrix(gray, k=k_eff, method=method)
        recon_u8 = np.clip(np.round(approx), 0, 255).astype(np.uint8)
        ref_u8 = np.clip(np.round(gray), 0, 255).astype(np.uint8)

        # Energy retention computed against total Frobenius energy ||A||_F^2
        total_energy = float(np.sum(gray ** 2))
        ret = float(np.sum(s_k ** 2) / max(total_energy, 1e-15))
        comp_stats = compression_ratio_full(h, w, k_eff, channels=1)
        s_out = s_k.tolist()
    elif mode in ("rgb", "ycbcr"):
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        h, w, _ = arr.shape
        k_eff = max(1, min(int(k), min(h, w)))
        ref_u8 = np.clip(np.round(arr), 0, 255).astype(np.uint8)

        work = rgb_to_ycbcr(arr) if mode == "ycbcr" else arr
        channels_out = []
        s_primary = np.array([], dtype=np.float64)
        total_energy = 0.0
        kept_energy = 0.0

        for c in range(3):
            ch = work[:, :, c]
            approx_c, s_c = compress_matrix(ch, k=k_eff, method=method)
            channels_out.append(approx_c)
            total_energy += float(np.sum(ch ** 2))
            kept_energy += float(np.sum(s_c ** 2))
            if c == 0:
                s_primary = s_c

        stacked = np.stack(channels_out, axis=-1)
        if mode == "ycbcr":
            stacked = ycbcr_to_rgb(stacked)
        recon_u8 = np.clip(np.round(stacked), 0, 255).astype(np.uint8)
        ret = float(kept_energy / max(total_energy, 1e-15))
        comp_stats = compression_ratio_full(h, w, k_eff, channels=3)
        s_out = s_primary.tolist()
    else:
        raise ValueError(f"Unsupported color mode: {mode!r}")

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return CompressionResult(
        reconstructed=recon_u8,
        singular_values=s_out,
        k=k_eff,
        mode=mode,
        method=method,
        block_size=None,
        psnr=psnr(ref_u8, recon_u8),
        ssim=ssim(ref_u8, recon_u8),
        mse=mse(ref_u8, recon_u8),
        energy_retained=min(1.0, max(0.0, ret)),
        compression_stats=comp_stats,
        elapsed_ms=elapsed_ms,
    )


def _compress_channel_blocks(
    channel: np.ndarray,
    block_size: int,
    k: int,
    method: SVDMethod,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compress a single 2D channel by partitioning into block_size x block_size tiles."""
    h, w = channel.shape
    pad_h = (block_size - (h % block_size)) % block_size
    pad_w = (block_size - (w % block_size)) % block_size
    padded = np.pad(channel, ((0, pad_h), (0, pad_w)), mode="edge")
    ph, pw = padded.shape

    out = np.zeros_like(padded, dtype=np.float64)
    avg_s = np.zeros(k, dtype=np.float64)
    n_blocks = 0
    kept_energy = 0.0

    for r in range(0, ph, block_size):
        for c in range(0, pw, block_size):
            blk = padded[r : r + block_size, c : c + block_size]
            approx, s_k = compress_matrix(blk, k=k, method=method)
            out[r : r + block_size, c : c + block_size] = approx
            avg_s[: len(s_k)] += s_k
            kept_energy += float(np.sum(s_k ** 2))
            n_blocks += 1

    avg_s /= max(n_blocks, 1)
    total_energy = float(np.sum(padded ** 2))
    ret = kept_energy / max(total_energy, 1e-15)
    return out[:h, :w], avg_s, ret


def compress_image_blocks(
    img: np.ndarray,
    block_size: int,
    k: int,
    mode: ColorMode = "rgb",
    method: SVDMethod = "power",
) -> CompressionResult:
    """Compress an image using block-based SVD (e.g., 8x8, 16x16, 32x32)."""
    t0 = time.perf_counter()
    if block_size < 2:
        raise ValueError("block_size must be at least 2.")

    arr = np.asarray(img, dtype=np.float64)
    k_eff = max(1, min(int(k), block_size))

    if mode == "grayscale" or arr.ndim == 2:
        gray = rgb_to_grayscale(arr)
        h, w = gray.shape
        approx, avg_s, ret = _compress_channel_blocks(gray, block_size, k_eff, method)
        recon_u8 = np.clip(np.round(approx), 0, 255).astype(np.uint8)
        ref_u8 = np.clip(np.round(gray), 0, 255).astype(np.uint8)
        comp_stats = compression_ratio_block(h, w, block_size, k_eff, channels=1)
        s_out = avg_s.tolist()
    elif mode in ("rgb", "ycbcr"):
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        h, w, _ = arr.shape
        ref_u8 = np.clip(np.round(arr), 0, 255).astype(np.uint8)
        work = rgb_to_ycbcr(arr) if mode == "ycbcr" else arr

        channels_out = []
        s_primary = np.array([], dtype=np.float64)
        ret_sum = 0.0
        for c in range(3):
            approx_c, avg_s_c, ret_c = _compress_channel_blocks(
                work[:, :, c], block_size, k_eff, method
            )
            channels_out.append(approx_c)
            ret_sum += ret_c
            if c == 0:
                s_primary = avg_s_c

        stacked = np.stack(channels_out, axis=-1)
        if mode == "ycbcr":
            stacked = ycbcr_to_rgb(stacked)
        recon_u8 = np.clip(np.round(stacked), 0, 255).astype(np.uint8)
        ret = ret_sum / 3.0
        comp_stats = compression_ratio_block(h, w, block_size, k_eff, channels=3)
        s_out = s_primary.tolist()
    else:
        raise ValueError(f"Unsupported color mode: {mode!r}")

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return CompressionResult(
        reconstructed=recon_u8,
        singular_values=s_out,
        k=k_eff,
        mode=mode,
        method=method,
        block_size=block_size,
        psnr=psnr(ref_u8, recon_u8),
        ssim=ssim(ref_u8, recon_u8),
        mse=mse(ref_u8, recon_u8),
        energy_retained=min(1.0, max(0.0, ret)),
        compression_stats=comp_stats,
        elapsed_ms=elapsed_ms,
    )
