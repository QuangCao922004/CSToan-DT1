"""FastAPI routes exposing Topic 1 (SVD Compression, Denoising, Benchmarks)."""

from __future__ import annotations

import time
from typing import Literal

import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app.math_core.baselines import median_filter
from app.math_core.compression import (
    ColorMode,
    compress_image,
    compress_image_blocks,
    rgb_to_grayscale,
)
from app.math_core.denoise import AutoKMethod, add_gaussian_noise, denoise_svd
from app.math_core.metrics import mse, psnr, ssim
from app.math_core.svd import (
    SVDMethod,
    eckart_young_errors,
    orthogonality_errors,
    reconstruct_from_svd,
    svd_jacobi,
    svd_numpy_reference,
    svd_power_iteration,
)
from app.services.image_io import (
    SAMPLE_CATALOG,
    decode_uploaded_image,
    generate_sample_image,
    jpeg_baseline,
    ndarray_to_base64_png,
)

router = APIRouter(prefix="/svd", tags=["svd"])


class BenchmarkRequest(BaseModel):
    rows: int = Field(default=64, ge=8, le=160)
    cols: int = Field(default=64, ge=8, le=160)
    rank_k: int = Field(default=15, ge=1, le=160)
    matrix_type: Literal["image", "random", "low_rank"] = "image"
    sample_name: str = "geometric"
    seed: int = 42


@router.get("/samples")
async def list_samples() -> dict:
    """Return built-in sample images with small previews for quick UI selection."""
    items = []
    for item in SAMPLE_CATALOG:
        preview = generate_sample_image(item["id"], size=128)
        items.append(
            {
                **item,
                "preview_base64": ndarray_to_base64_png(preview),
            }
        )
    return {"samples": items}


@router.post("/benchmark")
async def benchmark_svd_solvers(req: BenchmarkRequest) -> dict:
    """TV1: Compare Power Iteration + Deflation, One-Sided Jacobi, and NumPy LAPACK."""
    m, n = req.rows, req.cols
    r_max = min(m, n)
    k = max(1, min(req.rank_k, r_max))

    rng = np.random.default_rng(req.seed)
    if req.matrix_type == "image":
        sample = generate_sample_image(req.sample_name, size=max(m, n))
        gray = rgb_to_grayscale(sample)[:m, :n]
        A = gray
    elif req.matrix_type == "low_rank":
        true_r = max(2, min(10, r_max // 3))
        A = rng.standard_normal((m, true_r)) @ rng.standard_normal((true_r, n))
        A += 0.05 * rng.standard_normal((m, n))
    else:
        A = rng.standard_normal((m, n))

    ref = svd_numpy_reference(A, k=None)
    power = svd_power_iteration(A, k=k)
    jacobi = svd_jacobi(A, k=k)

    def _summarize(res, ref_full_s: np.ndarray) -> dict:
        A_k = reconstruct_from_svd(res.U, res.s, res.Vt, k=k)
        ey = eckart_young_errors(A, A_k, ref_full_s, k=k)
        orth = orthogonality_errors(res.U[:, :k], res.Vt[:k, :])
        s_diff = float(np.linalg.norm(res.s[:k] - ref_full_s[:k])) / max(
            float(np.linalg.norm(ref_full_s[:k])), 1e-12
        )
        return {
            "method": res.method,
            "elapsed_ms": round(res.elapsed_ms, 3),
            "iterations": res.iterations,
            "singular_value_rel_error": s_diff,
            **orth,
            **ey,
        }

    return {
        "shape": [m, n],
        "rank_k": k,
        "matrix_type": req.matrix_type,
        "reference_singular_values": ref.s[: min(50, len(ref.s))].tolist(),
        "results": [
            _summarize(ref, ref.s),
            _summarize(power, ref.s),
            _summarize(jacobi, ref.s),
        ],
    }


async def _load_input_image(
    file: UploadFile | None,
    sample_name: str,
    max_dim: int,
) -> np.ndarray:
    if file is not None:
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        try:
            return decode_uploaded_image(raw, max_dim=max_dim)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc
    return generate_sample_image(sample_name, size=max_dim)


@router.post("/compress")
async def compress_endpoint(
    file: UploadFile | None = File(default=None),
    sample_name: str = Form(default="geometric"),
    k: int = Form(default=20),
    mode: ColorMode = Form(default="rgb"),
    method: SVDMethod = Form(default="power"),
    block_size: int = Form(default=0),
    max_dim: int = Form(default=192),
    jpeg_quality: int = Form(default=50),
) -> dict:
    """TV2: Full-frame or block-based SVD image compression with JPEG baseline."""
    safe_dim = max(32, min(int(max_dim), 320))
    # Cap size for full-frame Jacobi so UI stays responsive
    if method == "jacobi" and block_size == 0 and safe_dim > 128:
        safe_dim = 128

    img = await _load_input_image(file, sample_name, max_dim=safe_dim)
    h, w = img.shape[:2]

    if block_size and block_size >= 4:
        bs = min(int(block_size), min(h, w))
        k_eff = max(1, min(int(k), bs))
        result = compress_image_blocks(img, block_size=bs, k=k_eff, mode=mode, method=method)
    else:
        k_eff = max(1, min(int(k), min(h, w)))
        result = compress_image(img, k=k_eff, mode=mode, method=method)

    # Full spectrum (via numpy ref on primary channel) for accurate energy curve plot
    primary_channel = rgb_to_grayscale(img) if mode == "grayscale" else img[:, :, 0].astype(np.float64)
    full_s = svd_numpy_reference(primary_channel).s
    cum_energy = (np.cumsum(full_s ** 2) / max(float(np.sum(full_s ** 2)), 1e-15)).tolist()

    orig_display = np.clip(np.round(rgb_to_grayscale(img)), 0, 255).astype(np.uint8) if mode == "grayscale" else img
    jpeg_res = jpeg_baseline(img, quality=jpeg_quality, grayscale=(mode == "grayscale"))

    return {
        "shape": [h, w],
        "max_rank": int(block_size if block_size and block_size >= 4 else min(h, w)),
        "k": result.k,
        "mode": result.mode,
        "method": result.method,
        "block_size": result.block_size,
        "original_base64": ndarray_to_base64_png(orig_display),
        "reconstructed_base64": ndarray_to_base64_png(result.reconstructed),
        "metrics": {
            "psnr": round(result.psnr, 3),
            "ssim": round(result.ssim, 4),
            "mse": round(result.mse, 3),
            "energy_retained": round(result.energy_retained, 5),
            "elapsed_ms": round(result.elapsed_ms, 2),
            **{key: round(val, 4) for key, val in result.compression_stats.items()},
        },
        "jpeg_baseline": {
            **jpeg_res,
            "psnr": round(jpeg_res["psnr"], 3),
            "ssim": round(jpeg_res["ssim"], 4),
            "mse": round(jpeg_res["mse"], 3),
            "byte_compression_ratio": round(jpeg_res["byte_compression_ratio"], 3),
            "elapsed_ms": round(jpeg_res["elapsed_ms"], 2),
        },
        "spectrum": {
            "singular_values": full_s[: min(100, len(full_s))].tolist(),
            "cumulative_energy": cum_energy[: min(100, len(cum_energy))],
        },
    }


@router.post("/denoise")
async def denoise_endpoint(
    file: UploadFile | None = File(default=None),
    sample_name: str = Form(default="portrait_synth"),
    noise_sigma: float = Form(default=25.0),
    auto_method: AutoKMethod = Form(default="gavish_donoho"),
    k_manual: int = Form(default=20),
    energy_threshold: float = Form(default=0.95),
    svd_method: SVDMethod = Form(default="numpy"),
    grayscale: bool = Form(default=False),
    median_kernel: int = Form(default=3),
    max_dim: int = Form(default=192),
    seed: int = Form(default=42),
) -> dict:
    """TV3: Gaussian denoising with auto-k selection and Median Filter baseline."""
    safe_dim = max(32, min(int(max_dim), 320))
    if svd_method == "jacobi" and safe_dim > 96:
        safe_dim = 96

    img_rgb = await _load_input_image(file, sample_name, max_dim=safe_dim)
    clean = np.clip(np.round(rgb_to_grayscale(img_rgb)), 0, 255).astype(np.uint8) if grayscale else img_rgb
    sigma_clamped = max(1.0, min(float(noise_sigma), 100.0))
    noisy = add_gaussian_noise(clean, sigma=sigma_clamped, seed=seed)

    svd_res = denoise_svd(
        noisy_img=noisy,
        clean_img=clean,
        auto_method=auto_method,
        k=k_manual if auto_method == "manual" else None,
        sigma=sigma_clamped,
        energy_threshold=energy_threshold,
        svd_method=svd_method,
    )

    k_med = int(median_kernel)
    if k_med % 2 == 0:
        k_med += 1
    k_med = max(3, min(k_med, 9))

    t0 = time.perf_counter()
    med_img = median_filter(noisy, kernel_size=k_med)
    med_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "shape": list(clean.shape[:2]),
        "noise_sigma": sigma_clamped,
        "auto_method": svd_res.auto_method,
        "svd_method": svd_res.svd_method,
        "chosen_k": svd_res.chosen_k,
        "threshold_value": svd_res.threshold_value,
        "images": {
            "clean_base64": ndarray_to_base64_png(clean),
            "noisy_base64": ndarray_to_base64_png(noisy),
            "svd_denoised_base64": ndarray_to_base64_png(svd_res.denoised),
            "median_denoised_base64": ndarray_to_base64_png(med_img),
        },
        "metrics": {
            "noisy": {
                "psnr": round(psnr(clean, noisy), 3),
                "ssim": round(ssim(clean, noisy), 4),
                "mse": round(mse(clean, noisy), 3),
            },
            "svd": {
                "psnr": round(svd_res.psnr or 0.0, 3),
                "ssim": round(svd_res.ssim or 0.0, 4),
                "mse": round(svd_res.mse or 0.0, 3),
                "elapsed_ms": round(svd_res.elapsed_ms, 2),
            },
            "median": {
                "kernel_size": k_med,
                "psnr": round(psnr(clean, med_img), 3),
                "ssim": round(ssim(clean, med_img), 4),
                "mse": round(mse(clean, med_img), 3),
                "elapsed_ms": round(med_ms, 2),
            },
        },
        "singular_values": svd_res.singular_values[: min(100, len(svd_res.singular_values))],
    }
