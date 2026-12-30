"""Image I/O utilities, JPEG baseline, and built-in procedural sample images.

Kept strictly outside ``app.math_core`` so the mathematical core stays pure.
"""

from __future__ import annotations

import base64
import io
import time
from typing import Literal

import numpy as np
from PIL import Image, ImageDraw

from app.math_core.metrics import mse, psnr, ssim

SampleName = Literal["geometric", "landscape", "checker_wave", "portrait_synth"]


def generate_sample_image(name: str = "geometric", size: int = 256) -> np.ndarray:
    """Generate deterministic synthetic RGB sample images (H, W, 3) uint8.

    Covers 3 distinct categories required by Topic 1:
    - geometric: sharp edges & high contrast shapes (tests ringing/block artifacts)
    - landscape: smooth gradients & multi-frequency waves (naturally low-rank)
    - checker_wave: fine periodic textures & text-like strokes
    - portrait_synth: smooth shaded ellipses & facial-like symmetry
    """
    y, x = np.mgrid[0:size, 0:size].astype(np.float64)
    yn = y / size
    xn = x / size

    if name == "landscape":
        # Sky gradient + mountains + lake reflection
        r = 40 + 180 * (1.0 - yn) + 25 * np.sin(6 * xn)
        g = 70 + 120 * (1.0 - yn) + 30 * np.cos(4 * xn + 2 * yn)
        b = 130 + 110 * (1.0 - yn)
        ridge = 0.52 + 0.12 * np.sin(5.0 * xn) + 0.06 * np.cos(13.0 * xn)
        mountain = yn > ridge
        r = np.where(mountain, 45 + 60 * (yn - ridge) * 3, r)
        g = np.where(mountain, 65 + 90 * (yn - ridge) * 3, g)
        b = np.where(mountain, 55 + 45 * (yn - ridge) * 3, b)
        # Sun
        sun = (xn - 0.72) ** 2 + (yn - 0.24) ** 2 < 0.012
        r = np.where(sun, 255, r)
        g = np.where(sun, 235, g)
        b = np.where(sun, 150, b)
        arr = np.stack([r, g, b], axis=-1)
        return np.clip(arr, 0, 255).astype(np.uint8)

    if name == "checker_wave":
        # Fine texture + smooth sinusoidal modulation
        tile = max(8, size // 16)
        checker = (((y // tile) + (x // tile)) % 2).astype(np.float64)
        wave = 0.5 + 0.5 * np.sin(2.0 * np.pi * (3 * xn + 2 * yn))
        r = 40 + 170 * checker * (0.4 + 0.6 * wave)
        g = 50 + 160 * (1.0 - checker) * wave + 45 * checker
        b = 90 + 140 * (0.5 + 0.5 * np.cos(2.0 * np.pi * (2 * xn - 3 * yn)))
        arr = np.stack([r, g, b], axis=-1)
        return np.clip(arr, 0, 255).astype(np.uint8)

    if name == "portrait_synth":
        # Soft shaded oval + symmetric features on smooth studio backdrop
        bg_r = 35 + 45 * (1.0 - yn)
        bg_g = 45 + 55 * (1.0 - yn)
        bg_b = 70 + 75 * (1.0 - yn)
        img = np.stack([bg_r, bg_g, bg_b], axis=-1)

        cx, cy = 0.5, 0.48
        dist_face = ((xn - cx) / 0.24) ** 2 + ((yn - cy) / 0.32) ** 2
        face_mask = dist_face <= 1.0
        shade = np.clip(1.0 - 0.35 * dist_face + 0.15 * (0.5 - xn), 0.4, 1.1)
        img[:, :, 0] = np.where(face_mask, 232 * shade, img[:, :, 0])
        img[:, :, 1] = np.where(face_mask, 190 * shade, img[:, :, 1])
        img[:, :, 2] = np.where(face_mask, 165 * shade, img[:, :, 2])

        # Eyes
        for ex in (0.41, 0.59):
            eye = ((xn - ex) / 0.045) ** 2 + ((yn - 0.42) / 0.025) ** 2 <= 1.0
            pupil = ((xn - ex) / 0.018) ** 2 + ((yn - 0.42) / 0.018) ** 2 <= 1.0
            img[eye] = [245, 245, 245]
            img[pupil] = [30, 35, 50]

        # Shoulders
        shoulders = ((xn - 0.5) / 0.42) ** 2 + ((yn - 0.98) / 0.24) ** 2 <= 1.0
        img[shoulders] = [50, 95, 145]
        return np.clip(img, 0, 255).astype(np.uint8)

    # Default: "geometric" (sharp shapes + text strokes using PIL)
    pil_img = Image.new("RGB", (size, size), color=(24, 30, 44))
    draw = ImageDraw.Draw(pil_img)
    # Gradient-like background bands
    for row in range(0, size, 4):
        shade = int(20 + 35 * (row / size))
        draw.rectangle([0, row, size, row + 4], fill=(shade, shade + 8, shade + 24))
    # Colored geometric shapes
    draw.rectangle([int(size * 0.08), int(size * 0.1), int(size * 0.48), int(size * 0.48)], fill=(235, 95, 75))
    draw.ellipse([int(size * 0.42), int(size * 0.16), int(size * 0.9), int(size * 0.64)], fill=(65, 180, 225))
    draw.polygon(
        [
            (int(size * 0.12), int(size * 0.88)),
            (int(size * 0.46), int(size * 0.45)),
            (int(size * 0.72), int(size * 0.88)),
        ],
        fill=(245, 200, 75),
    )
    # Crisp white grid lines
    for i in range(1, 5):
        pos = int(size * i / 5)
        draw.line([(pos, 0), (pos, size)], fill=(240, 244, 248), width=2)
    return np.asarray(pil_img, dtype=np.uint8)


SAMPLE_CATALOG = [
    {
        "id": "geometric",
        "name": "Hình học & Biên sắc nét",
        "description": "Đa giác, đường tròn, lưới trắng — đánh giá hiện tượng ringing và biên sắc.",
    },
    {
        "id": "landscape",
        "name": "Phong cảnh mượt",
        "description": "Chuyển sắc bầu trời và dãy núi — hạng thấp tự nhiên, nén SVD rất hiệu quả.",
    },
    {
        "id": "portrait_synth",
        "name": "Chân dung tổng hợp",
        "description": "Chủ thể đối xứng và độ chuyển sáng mượt trên nền tối.",
    },
    {
        "id": "checker_wave",
        "name": "Kết cấu & Sóng tuần hoàn",
        "description": "Bàn cờ kết hợp sóng sin — kiểm thử nén theo khối và khử nhiễu.",
    },
]


def decode_uploaded_image(raw_bytes: bytes, max_dim: int = 256) -> np.ndarray:
    """Decode uploaded image bytes to RGB uint8 ndarray, resizing if larger than max_dim."""
    img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    w, h = img.size
    if max(w, h) > max_dim:
        scale = max_dim / max(w, h)
        new_size = (max(8, int(round(w * scale))), max(8, int(round(h * scale))))
        img = img.resize(new_size, Image.Resampling.LANCZOS)
    return np.asarray(img, dtype=np.uint8)


def ndarray_to_base64_png(arr: np.ndarray) -> str:
    """Encode a 2D (grayscale) or 3D (RGB) uint8 array as a base64 PNG data URL."""
    u8 = np.clip(np.round(arr), 0, 255).astype(np.uint8)
    mode = "L" if u8.ndim == 2 else "RGB"
    img = Image.fromarray(u8, mode=mode)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def jpeg_baseline(img: np.ndarray, quality: int = 50, grayscale: bool = False) -> dict:
    """Compress image with JPEG via Pillow and return metrics + base64 image."""
    t0 = time.perf_counter()
    u8 = np.clip(np.round(img), 0, 255).astype(np.uint8)
    if grayscale and u8.ndim == 3:
        pil_in = Image.fromarray(u8, mode="RGB").convert("L")
        ref = np.asarray(pil_in, dtype=np.uint8)
    elif u8.ndim == 2:
        pil_in = Image.fromarray(u8, mode="L")
        ref = u8
    else:
        pil_in = Image.fromarray(u8, mode="RGB")
        ref = u8

    buf = io.BytesIO()
    q = max(1, min(95, int(quality)))
    pil_in.save(buf, format="JPEG", quality=q)
    jpeg_bytes = buf.getvalue()

    pil_out = Image.open(io.BytesIO(jpeg_bytes))
    recon = np.asarray(pil_out, dtype=np.uint8)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    raw_bytes = ref.size  # uint8 = 1 byte per channel pixel
    return {
        "image_base64": ndarray_to_base64_png(recon),
        "quality": q,
        "jpeg_bytes": len(jpeg_bytes),
        "raw_bytes": int(raw_bytes),
        "byte_compression_ratio": float(raw_bytes / max(len(jpeg_bytes), 1)),
        "psnr": psnr(ref, recon),
        "ssim": ssim(ref, recon),
        "mse": mse(ref, recon),
        "elapsed_ms": elapsed_ms,
    }
