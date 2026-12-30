"""Unit tests for isolated math_core algorithms and FastAPI endpoints."""

from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from app.main import app
from app.math_core import (
    add_gaussian_noise,
    compress_image,
    compress_image_blocks,
    denoise_svd,
    eckart_young_errors,
    median_filter,
    orthogonality_errors,
    psnr,
    reconstruct_from_svd,
    select_k_gavish_donoho,
    ssim,
    svd_jacobi,
    svd_numpy_reference,
    svd_power_iteration,
)
from app.services.image_io import generate_sample_image


def test_custom_svd_matches_numpy_and_eckart_young() -> None:
    rng = np.random.default_rng(123)
    A = rng.standard_normal((32, 24))
    k = 10

    ref = svd_numpy_reference(A)
    pwr = svd_power_iteration(A, k=k, tol=1e-10)
    jac = svd_jacobi(A, k=k, tol=1e-10)

    # Singular values agree closely with LAPACK reference
    assert np.allclose(pwr.s, ref.s[:k], rtol=1e-4, atol=1e-5)
    assert np.allclose(jac.s, ref.s[:k], rtol=1e-6, atol=1e-6)

    # Orthogonality of U and V
    for res in (pwr, jac):
        orth = orthogonality_errors(res.U, res.Vt)
        assert orth["u_orthogonality_error"] < 1e-6
        assert orth["v_orthogonality_error"] < 1e-6

        A_k = reconstruct_from_svd(res.U, res.s, res.Vt, k=k)
        ey = eckart_young_errors(A, A_k, ref.s, k=k)
        assert ey["frobenius_gap"] < 1e-4
        assert ey["spectral_gap"] < 1e-4


def test_svd_jacobi_wide_matrix() -> None:
    rng = np.random.default_rng(7)
    A = rng.standard_normal((16, 28))
    ref = svd_numpy_reference(A)
    jac = svd_jacobi(A)
    assert np.allclose(jac.s, ref.s, rtol=1e-6, atol=1e-6)
    recon = reconstruct_from_svd(jac.U, jac.s, jac.Vt)
    assert np.linalg.norm(A - recon, ord="fro") < 1e-7


def test_image_compression_full_and_blocks() -> None:
    img = generate_sample_image("landscape", size=64)

    res_rgb = compress_image(img, k=12, mode="rgb", method="power")
    assert res_rgb.reconstructed.shape == img.shape
    assert res_rgb.psnr > 25.0
    assert 0.0 < res_rgb.ssim <= 1.0
    assert res_rgb.compression_stats["param_compression_ratio"] > 1.0

    res_ycbcr = compress_image(img, k=12, mode="ycbcr", method="numpy")
    assert res_ycbcr.reconstructed.shape == img.shape
    assert res_ycbcr.psnr > 25.0

    res_blk = compress_image_blocks(img, block_size=16, k=4, mode="grayscale", method="jacobi")
    assert res_blk.reconstructed.shape == (64, 64)
    assert res_blk.psnr > 24.0


def test_gaussian_denoise_and_median_baseline() -> None:
    clean = generate_sample_image("portrait_synth", size=64)
    noisy = add_gaussian_noise(clean, sigma=25.0, seed=42)
    noisy_psnr = psnr(clean, noisy)

    svd_res = denoise_svd(noisy, clean_img=clean, auto_method="gavish_donoho", sigma=25.0)
    assert svd_res.psnr is not None
    assert svd_res.psnr > noisy_psnr + 2.0
    assert svd_res.chosen_k >= 1

    med = median_filter(noisy, kernel_size=3)
    assert psnr(clean, med) > noisy_psnr
    assert ssim(clean, med) > ssim(clean, noisy)


def test_gavish_donoho_recovers_low_rank_signal() -> None:
    rng = np.random.default_rng(0)
    u = rng.standard_normal((80, 5))
    v = rng.standard_normal((5, 80))
    signal = 25.0 * (u @ v)
    noisy = signal + rng.normal(0.0, 2.0, size=(80, 80))
    s = svd_numpy_reference(noisy).s
    k_est, _ = select_k_gavish_donoho(s, noisy.shape, sigma=2.0)
    assert k_est == 5


def test_fastapi_endpoints() -> None:
    client = TestClient(app)

    r_health = client.get("/api/v1/health")
    assert r_health.status_code == 200
    assert r_health.json() == {"status": "ok"}

    r_samples = client.get("/api/v1/svd/samples")
    assert r_samples.status_code == 200
    assert len(r_samples.json()["samples"]) == 4

    r_bench = client.post(
        "/api/v1/svd/benchmark",
        json={"rows": 32, "cols": 32, "rank_k": 8, "matrix_type": "image"},
    )
    assert r_bench.status_code == 200
    assert len(r_bench.json()["results"]) == 3

    r_comp = client.post(
        "/api/v1/svd/compress",
        data={"sample_name": "geometric", "k": "10", "mode": "rgb", "method": "power", "max_dim": "64"},
    )
    assert r_comp.status_code == 200
    assert r_comp.json()["metrics"]["psnr"] > 15.0

    r_denoise = client.post(
        "/api/v1/svd/denoise",
        data={"sample_name": "portrait_synth", "noise_sigma": "20", "auto_method": "gavish_donoho", "max_dim": "64"},
    )
    assert r_denoise.status_code == 200
    assert r_denoise.json()["metrics"]["svd"]["psnr"] > r_denoise.json()["metrics"]["noisy"]["psnr"]
