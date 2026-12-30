"""Isolated mathematical core for Topic 1: SVD in Image Compression & Denoising.

This package intentionally has ZERO web-framework (FastAPI) or UI dependencies.
All core linear algebra algorithms (Power Iteration + Deflation SVD, One-Sided
Jacobi SVD, Eckart-Young verification, SSIM/PSNR, Gavish-Donoho optimal hard
threshold, median filter) are implemented directly on top of NumPy array
primitives. ``numpy.linalg.svd`` is ONLY invoked inside ``svd_numpy_reference``
for benchmarking and accuracy verification.
"""

from .svd import (
    SVDResult,
    eckart_young_errors,
    orthogonality_errors,
    reconstruct_from_svd,
    svd_jacobi,
    svd_numpy_reference,
    svd_power_iteration,
)
from .metrics import (
    compression_ratio_block,
    compression_ratio_full,
    energy_retention,
    mse,
    psnr,
    ssim,
)
from .compression import (
    CompressionResult,
    compress_image,
    compress_image_blocks,
    compress_matrix,
)
from .denoise import (
    DenoiseResult,
    add_gaussian_noise,
    denoise_svd,
    select_k_elbow,
    select_k_energy,
    select_k_gavish_donoho,
)
from .baselines import median_filter

__all__ = [
    "SVDResult",
    "svd_power_iteration",
    "svd_jacobi",
    "svd_numpy_reference",
    "reconstruct_from_svd",
    "eckart_young_errors",
    "orthogonality_errors",
    "mse",
    "psnr",
    "ssim",
    "energy_retention",
    "compression_ratio_full",
    "compression_ratio_block",
    "CompressionResult",
    "compress_matrix",
    "compress_image",
    "compress_image_blocks",
    "DenoiseResult",
    "add_gaussian_noise",
    "select_k_energy",
    "select_k_gavish_donoho",
    "select_k_elbow",
    "denoise_svd",
    "median_filter",
]
