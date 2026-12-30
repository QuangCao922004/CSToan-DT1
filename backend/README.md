# Backend — Đề tài 1: SVD trong Nén ảnh & Khử nhiễu

## Cấu trúc thư mục

- `app/math_core/` — **Phần toán học lõi được cô lập hoàn toàn** (không phụ thuộc FastAPI/UI, chỉ dùng phép toán mảng cơ bản của NumPy):
  - `svd.py`: Tự cài đặt SVD bằng **Power Iteration + Deflation (Modified Gram–Schmidt)** và **One-Sided Jacobi**, kèm kiểm chứng trực giao & định lý **Eckart–Young**, và hàm đối chiếu `np.linalg.svd`.
  - `metrics.py`: Tự cài đặt MSE, PSNR, SSIM (Wang et al. 2004), tỉ lệ nén toàn ảnh / theo khối, năng lượng tích lũy.
  - `compression.py`: Nén ảnh xám, RGB, YCbCr và nén theo khối (Block-based SVD).
  - `denoise.py`: Thêm nhiễu Gauss, chọn hạng $k$ tự động (**Gavish–Donoho Optimal Hard Threshold**, ngưỡng năng lượng, Elbow).
  - `baselines.py`: Bộ lọc trung vị (Median filter) tự cài đặt bằng NumPy.
- `app/services/image_io.py` — Đọc/ghi ảnh, JPEG baseline (Pillow), bộ ảnh mẫu tổng hợp.
- `app/api/routes/svd.py` — Các API endpoint `/api/v1/svd/{samples,benchmark,compress,denoise}`.
- `tests/test_math_core.py` — Kiểm thử tự động cho toàn bộ lõi toán và API.

## Cài đặt & Chạy

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Chạy kiểm thử lõi toán + API
python -m pytest -v

# Chạy server phát triển
uvicorn app.main:app --reload
```

- API docs (Swagger): `http://127.0.0.1:8000/docs`
- Health check: `http://127.0.0.1:8000/api/v1/health`
