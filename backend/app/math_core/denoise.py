"""Gaussian denoising with automatic rank-k selection via SVD (TV3).

Includes:
- Additive White Gaussian Noise (AWGN) generator
- Automatic rank selection:
  1. Gavish-Donoho (2014) Optimal Hard Threshold for Singular Values
     (both known-sigma and unknown-sigma median-based formulas)
  2. Cumulative Frobenius energy threshold
  3. Elbow / Knee curvature heuristic
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Literal

import numpy as np

from .metrics import mse, psnr, ssim
from .svd import SVDMethod, compute_svd, reconstruct_from_svd

AutoKMethod = Literal["gavish_donoho", "energy", "elbow", "manual"]


@dataclass
class DenoiseResult:
    """Output of SVD-based Gaussian denoising."""

    denoised: np.ndarray  # uint8
    chosen_k: int
    threshold_value: float | None
    singular_values: list[float]
    auto_method: str
    svd_method: str
    elapsed_ms: float
    psnr: float | None = None
    ssim: float | None = None
    mse: float | None = None


def add_gaussian_noise(
    img: np.ndarray,
    sigma: float,
    seed: int | None = 42,
) -> np.ndarray:
    """Add zero-mean Gaussian noise N(0, sigma^2) and clip to [0, 255] uint8."""
    rng = np.random.default_rng(seed)
    noisy = np.asarray(img, dtype=np.float64) + rng.normal(0.0, sigma, size=img.shape)
    return np.clip(np.round(noisy), 0, 255).astype(np.uint8)


def select_k_energy(singular_values: np.ndarray, threshold: float = 0.95) -> tuple[int, float]:
    """Select smallest k whose cumulative squared energy >= threshold."""
    s = np.asarray(singular_values, dtype=np.float64)
    if s.size == 0:
        return 1, 0.0
    total = float(np.sum(s ** 2))
    if total <= 1e-15:
        return 1, 0.0
    cum = np.cumsum(s ** 2) / total
    idx = int(np.searchsorted(cum, threshold))
    k = max(1, min(idx + 1, len(s)))
    return k, float(s[k - 1])


def _omega_unknown_sigma(beta: float) -> float:
    """Gavish-Donoho (2014) polynomial approximation for unknown noise level."""
    return 0.56 * (beta ** 3) - 0.95 * (beta ** 2) + 1.82 * beta + 1.43


def _lambda_known_sigma(beta: float) -> float:
    """Gavish-Donoho (2014) optimal hard threshold coefficient for known sigma."""
    return float(
        np.sqrt(2.0 * (beta + 1.0) + (8.0 * beta) / ((beta + 1.0) + np.sqrt(beta ** 2 + 14.0 * beta + 1.0)))
    )


def select_k_gavish_donoho(
    singular_values: np.ndarray,
    shape: tuple[int, int],
    sigma: float | None = None,
) -> tuple[int, float]:
    """Select optimal hard threshold rank k using Gavish & Donoho (2014).

    For an m x n matrix (let m <= n, beta = m / n):
    - Known sigma:   tau = lambda*(beta) * sqrt(n) * sigma
    - Unknown sigma: tau = omega(beta) * median(singular_values)
    """
    s = np.asarray(singular_values, dtype=np.float64)
    if s.size == 0:
        return 1, 0.0

    m, n = shape
    m_small, n_large = (m, n) if m <= n else (n, m)
    beta = m_small / max(n_large, 1)

    if sigma is not None and sigma > 0:
        tau = _lambda_known_sigma(beta) * np.sqrt(n_large) * float(sigma)
    else:
        s_med = float(np.median(s))
        tau = _omega_unknown_sigma(beta) * s_med

    k = int(np.sum(s > tau))
    k = max(1, min(k, len(s)))
    return k, float(tau)


def select_k_elbow(singular_values: np.ndarray) -> tuple[int, float]:
    """Select k via maximum perpendicular distance to the chord (knee/elbow)."""
    s = np.asarray(singular_values, dtype=np.float64)
    n = len(s)
    if n <= 2:
        return 1, float(s[0]) if n > 0 else 0.0

    x = np.linspace(0.0, 1.0, n)
    s_min, s_max = float(s[-1]), float(s[0])
    y = (s - s_min) / max(s_max - s_min, 1e-12)

    # Line from (x[0], y[0]) to (x[-1], y[-1])
    p1 = np.array([x[0], y[0]])
    p2 = np.array([x[-1], y[-1]])
    line_vec = p2 - p1
    line_norm = float(np.linalg.norm(line_vec))
    if line_norm < 1e-12:
        return 1, float(s[0])

    pts = np.column_stack([x, y])
    vecs = pts - p1
    # 2D cross product magnitude / line_norm
    dists = np.abs(line_vec[0] * vecs[:, 1] - line_vec[1] * vecs[:, 0]) / line_norm
    k = max(1, int(np.argmax(dists)) + 1)
    return k, float(s[k - 1])


def _choose_k(
    s: np.ndarray,
    shape: tuple[int, int],
    auto_method: AutoKMethod,
    k_manual: int | None,
    sigma: float | None,
    energy_threshold: float,
) -> tuple[int, float | None]:
    if auto_method == "manual" and k_manual is not None:
        k = max(1, min(int(k_manual), len(s)))
        return k, float(s[k - 1])
    if auto_method == "gavish_donoho":
        return select_k_gavish_donoho(s, shape=shape, sigma=sigma)
    if auto_method == "energy":
        return select_k_energy(s, threshold=energy_threshold)
    if auto_method == "elbow":
        return select_k_elbow(s)
    raise ValueError(f"Unsupported auto_method: {auto_method!r}")


def denoise_svd(
    noisy_img: np.ndarray,
    clean_img: np.ndarray | None = None,
    auto_method: AutoKMethod = "gavish_donoho",
    k: int | None = None,
    sigma: float | None = None,
    energy_threshold: float = 0.95,
    svd_method: SVDMethod = "numpy",
) -> DenoiseResult:
    """Denoise a 2D or 3D image via truncated SVD with automatic or manual k.

    Note: For automatic k selection (especially Gavish-Donoho), we need the
    full singular value spectrum (or enough singular values to compute the
    median/threshold). ``svd_method`` defaults to ``numpy`` for speed on full
    spectrum, or can be set to ``power`` / ``jacobi``.
    """
    t0 = time.perf_counter()
    arr = np.asarray(noisy_img, dtype=np.float64)

    if arr.ndim == 2:
        res = compute_svd(arr, k=None, method=svd_method)
        chosen_k, tau = _choose_k(res.s, arr.shape, auto_method, k, sigma, energy_threshold)
        approx = reconstruct_from_svd(res.U, res.s, res.Vt, k=chosen_k)
        denoised_u8 = np.clip(np.round(approx), 0, 255).astype(np.uint8)
        s_out = res.s.tolist()
    elif arr.ndim == 3:
        channels = []
        chosen_ks = []
        tau_primary: float | None = None
        s_primary = np.array([], dtype=np.float64)

        for c in range(arr.shape[2]):
            ch = arr[:, :, c]
            res = compute_svd(ch, k=None, method=svd_method)
            ck, tau_c = _choose_k(res.s, ch.shape, auto_method, k, sigma, energy_threshold)
            approx_c = reconstruct_from_svd(res.U, res.s, res.Vt, k=ck)
            channels.append(approx_c)
            chosen_ks.append(ck)
            if c == 0:
                s_primary = res.s
                tau_primary = tau_c

        denoised_u8 = np.clip(np.round(np.stack(channels, axis=-1)), 0, 255).astype(np.uint8)
        chosen_k = int(round(float(np.mean(chosen_ks))))
        tau = tau_primary
        s_out = s_primary.tolist()
    else:
        raise ValueError("Input image must be 2D or 3D.")

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    result = DenoiseResult(
        denoised=denoised_u8,
        chosen_k=chosen_k,
        threshold_value=tau,
        singular_values=s_out,
        auto_method=auto_method,
        svd_method=svd_method,
        elapsed_ms=elapsed_ms,
    )
    if clean_img is not None:
        ref = np.clip(np.round(np.asarray(clean_img, dtype=np.float64)), 0, 255).astype(np.uint8)
        result.psnr = psnr(ref, denoised_u8)
        result.ssim = ssim(ref, denoised_u8)
        result.mse = mse(ref, denoised_u8)
    return result
