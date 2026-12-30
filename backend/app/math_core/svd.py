"""Core SVD implementations from scratch (TV1) and mathematical verification.

Algorithms implemented using only basic NumPy matrix/vector operations:
1. Power Iteration with Hotelling Deflation + Modified Gram-Schmidt
   re-orthogonalization (``svd_power_iteration``).
2. One-Sided Jacobi SVD via Givens rotations (``svd_jacobi``).

``svd_numpy_reference`` wraps ``np.linalg.svd`` strictly as a reference
baseline for accuracy and runtime benchmarking.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Literal

import numpy as np

SVDMethod = Literal["power", "jacobi", "numpy"]


@dataclass
class SVDResult:
    """Thin Singular Value Decomposition A ≈ U @ diag(s) @ Vt."""

    U: np.ndarray  # shape (m, r)
    s: np.ndarray  # shape (r,), descending non-negative
    Vt: np.ndarray  # shape (r, n)
    method: str
    elapsed_ms: float
    iterations: int = 0


def _reorthogonalize(vec: np.ndarray, basis: list[np.ndarray]) -> np.ndarray:
    """Modified Gram-Schmidt orthogonalization against an orthonormal basis."""
    w = vec.copy()
    for q in basis:
        w -= np.dot(q, w) * q
    return w


def svd_power_iteration(
    A: np.ndarray,
    k: int | None = None,
    max_iter: int = 500,
    tol: float = 1e-9,
    seed: int = 42,
) -> SVDResult:
    """Compute truncated SVD using Power Iteration with deflation.

    Instead of forming A^T A explicitly (which squares the condition number
    kappa(A^T A) = kappa(A)^2), each power step computes:
        u <- A @ v,   u <- u / ||u||
        v <- A^T @ u, v <- v / ||v||
    and applies Modified Gram-Schmidt re-orthogonalization against previously
    extracted singular vectors to prevent orthogonality drift during deflation.

    Complexity: O(k * iter * m * n).
    """
    t0 = time.perf_counter()
    M = np.asarray(A, dtype=np.float64)
    if M.ndim != 2:
        raise ValueError("Input matrix A must be 2-dimensional.")

    m, n = M.shape
    r_max = min(m, n)
    target_k = r_max if k is None else max(1, min(int(k), r_max))

    rng = np.random.default_rng(seed)
    residual = M.copy()

    u_list: list[np.ndarray] = []
    v_list: list[np.ndarray] = []
    s_list: list[float] = []
    total_iters = 0

    for _ in range(target_k):
        # Initialize v orthogonal to already found right singular vectors
        v = rng.standard_normal(n)
        v = _reorthogonalize(v, v_list)
        v_norm = float(np.linalg.norm(v))
        if v_norm < 1e-14:
            # Fallback to canonical basis vector if random vector collapsed
            for idx in range(n):
                e = np.zeros(n, dtype=np.float64)
                e[idx] = 1.0
                e = _reorthogonalize(e, v_list)
                v_norm = float(np.linalg.norm(e))
                if v_norm >= 1e-14:
                    v = e
                    break
            else:
                break
        v /= v_norm

        sigma_prev = 0.0
        sigma = 0.0
        u = np.zeros(m, dtype=np.float64)

        for it in range(1, max_iter + 1):
            total_iters += 1
            # u = residual @ v
            u = residual @ v
            u = _reorthogonalize(u, u_list)
            sigma = float(np.linalg.norm(u))
            if sigma < 1e-13:
                u = np.zeros(m, dtype=np.float64)
                break
            u /= sigma

            # v = residual^T @ u
            v_next = residual.T @ u
            v_next = _reorthogonalize(v_next, v_list)
            v_next_norm = float(np.linalg.norm(v_next))
            if v_next_norm < 1e-13:
                break
            v_next /= v_next_norm

            # Convergence check on both singular value and subspace alignment
            rel_sigma_diff = abs(sigma - sigma_prev) / max(sigma, 1e-12)
            vec_align = 1.0 - abs(float(np.dot(v, v_next)))
            v = v_next
            sigma_prev = sigma
            if rel_sigma_diff < tol and vec_align < tol:
                break

        if sigma < 1e-13:
            # Remaining singular values are effectively zero
            u_fallback = rng.standard_normal(m)
            u_fallback = _reorthogonalize(u_fallback, u_list)
            u_norm = float(np.linalg.norm(u_fallback))
            if u_norm > 1e-14:
                u = u_fallback / u_norm
            else:
                u = np.zeros(m, dtype=np.float64)
            u_list.append(u)
            v_list.append(v)
            s_list.append(0.0)
            continue

        # Final Rayleigh-like refinement for exact singular value
        sigma = float(u @ (M @ v))
        if sigma < 0:
            sigma = -sigma
            u = -u

        u_list.append(u)
        v_list.append(v)
        s_list.append(sigma)

        # Hotelling deflation: R <- R - sigma * u @ v^T
        residual -= sigma * np.outer(u, v)

    U = np.column_stack(u_list) if u_list else np.zeros((m, 0), dtype=np.float64)
    s = np.array(s_list, dtype=np.float64)
    Vt = np.vstack(v_list) if v_list else np.zeros((0, n), dtype=np.float64)

    # Sort descending to guarantee strict ordering
    order = np.argsort(s)[::-1]
    U = U[:, order]
    s = s[order]
    Vt = Vt[order, :]

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return SVDResult(
        U=U,
        s=s,
        Vt=Vt,
        method="power",
        elapsed_ms=elapsed_ms,
        iterations=total_iters,
    )


def svd_jacobi(
    A: np.ndarray,
    k: int | None = None,
    max_sweeps: int = 40,
    tol: float = 1e-10,
) -> SVDResult:
    """Compute thin SVD using One-Sided Jacobi (Hestenes) method.

    Applies orthogonal Givens rotations J(p, q, theta) on the right of B = A
    so that columns of B become mutually orthogonal:
        B_final = A @ V,   with columns b_i = sigma_i * u_i.
    If m < n, we compute the Jacobi SVD of A^T and swap U and V^T so the
    inner loop always operates on the smaller dimension r = min(m, n).

    Complexity: O(sweeps * m * n * min(m, n)) worst-case; typically converges
    in 5–10 sweeps with very high relative accuracy even for small singular values.
    """
    t0 = time.perf_counter()
    M = np.asarray(A, dtype=np.float64)
    if M.ndim != 2:
        raise ValueError("Input matrix A must be 2-dimensional.")

    m, n = M.shape
    transposed = False
    if m < n:
        B = M.T.copy()  # now rows >= cols
        transposed = True
    else:
        B = M.copy()

    rows, cols = B.shape
    V = np.eye(cols, dtype=np.float64)
    sweeps_done = 0

    for sweep in range(1, max_sweeps + 1):
        sweeps_done = sweep
        converged = True

        for p in range(cols - 1):
            for q in range(p + 1, cols):
                bp = B[:, p]
                bq = B[:, q]

                alpha = float(np.dot(bp, bp))
                beta = float(np.dot(bq, bq))
                gamma = float(np.dot(bp, bq))

                # Skip pair if already orthogonal within tolerance
                if abs(gamma) <= tol * np.sqrt(alpha * beta + 1e-30):
                    continue

                converged = False
                zeta = (beta - alpha) / (2.0 * gamma)
                t = np.sign(zeta) / (abs(zeta) + np.sqrt(1.0 + zeta * zeta))
                if zeta == 0.0:
                    t = 1.0
                c = 1.0 / np.sqrt(1.0 + t * t)
                s_rot = c * t

                # Apply Givens rotation to columns p, q of B and V
                B_p_new = c * bp - s_rot * bq
                B_q_new = s_rot * bp + c * bq
                B[:, p] = B_p_new
                B[:, q] = B_q_new

                vp = V[:, p].copy()
                vq = V[:, q].copy()
                V[:, p] = c * vp - s_rot * vq
                V[:, q] = s_rot * vp + c * vq

        if converged:
            break

    # Extract singular values as column norms of B
    s = np.linalg.norm(B, axis=0)
    U = np.zeros_like(B)
    for j in range(cols):
        if s[j] > 1e-14:
            U[:, j] = B[:, j] / s[j]

    # Sort descending
    order = np.argsort(s)[::-1]
    s = s[order]
    U = U[:, order]
    V = V[:, order]

    if transposed:
        # Original A = (A^T)^T = (U_t @ diag(s) @ V_t^T)^T = V_t @ diag(s) @ U_t^T
        U_final = V
        Vt_final = U.T
    else:
        U_final = U
        Vt_final = V.T

    if k is not None:
        target_k = max(1, min(int(k), len(s)))
        U_final = U_final[:, :target_k]
        s = s[:target_k]
        Vt_final = Vt_final[:target_k, :]

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return SVDResult(
        U=U_final,
        s=s,
        Vt=Vt_final,
        method="jacobi",
        elapsed_ms=elapsed_ms,
        iterations=sweeps_done,
    )


def svd_numpy_reference(A: np.ndarray, k: int | None = None) -> SVDResult:
    """Reference SVD using NumPy/LAPACK (ONLY for benchmarking & comparison)."""
    t0 = time.perf_counter()
    M = np.asarray(A, dtype=np.float64)
    U, s, Vt = np.linalg.svd(M, full_matrices=False)
    if k is not None:
        target_k = max(1, min(int(k), len(s)))
        U = U[:, :target_k]
        s = s[:target_k]
        Vt = Vt[:target_k, :]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return SVDResult(U=U, s=s, Vt=Vt, method="numpy", elapsed_ms=elapsed_ms, iterations=0)


def compute_svd(A: np.ndarray, k: int | None = None, method: SVDMethod = "power") -> SVDResult:
    """Dispatch helper to run the selected SVD solver."""
    if method == "power":
        return svd_power_iteration(A, k=k)
    if method == "jacobi":
        return svd_jacobi(A, k=k)
    if method == "numpy":
        return svd_numpy_reference(A, k=k)
    raise ValueError(f"Unknown SVD method: {method!r}")


def reconstruct_from_svd(
    U: np.ndarray,
    s: np.ndarray,
    Vt: np.ndarray,
    k: int | None = None,
) -> np.ndarray:
    """Reconstruct rank-k approximation A_k = U[:, :k] @ diag(s[:k]) @ Vt[:k, :]."""
    if k is None:
        k = len(s)
    k = max(1, min(int(k), len(s)))
    return (U[:, :k] * s[:k]) @ Vt[:k, :]


def orthogonality_errors(U: np.ndarray, Vt: np.ndarray) -> dict[str, float]:
    """Measure ||U^T U - I||_F and ||V^T V - I||_F."""
    r = U.shape[1]
    eye = np.eye(r, dtype=np.float64)
    err_u = float(np.linalg.norm(U.T @ U - eye, ord="fro"))
    err_v = float(np.linalg.norm(Vt @ Vt.T - eye, ord="fro"))
    return {"u_orthogonality_error": err_u, "v_orthogonality_error": err_v}


def eckart_young_errors(
    A: np.ndarray,
    A_k: np.ndarray,
    full_singular_values: np.ndarray,
    k: int,
) -> dict[str, float]:
    """Verify the Eckart-Young-Mirsky theorem empirically vs theoretically.

    Theory:
        ||A - A_k||_F = sqrt(sum_{i=k+1}^r sigma_i^2)
        ||A - A_k||_2 = sigma_{k+1} (or 0 if k >= r)
    """
    diff = np.asarray(A, dtype=np.float64) - np.asarray(A_k, dtype=np.float64)
    empirical_fro = float(np.linalg.norm(diff, ord="fro"))
    empirical_spec = float(np.linalg.norm(diff, ord=2))

    tail = full_singular_values[k:] if k < len(full_singular_values) else np.array([], dtype=np.float64)
    theoretical_fro = float(np.sqrt(np.sum(tail ** 2))) if tail.size > 0 else 0.0
    theoretical_spec = float(tail[0]) if tail.size > 0 else 0.0

    rel_fro = empirical_fro / max(float(np.linalg.norm(A, ord="fro")), 1e-12)
    return {
        "empirical_frobenius_error": empirical_fro,
        "theoretical_frobenius_error": theoretical_fro,
        "frobenius_gap": abs(empirical_fro - theoretical_fro),
        "empirical_spectral_error": empirical_spec,
        "theoretical_spectral_error": theoretical_spec,
        "spectral_gap": abs(empirical_spec - theoretical_spec),
        "relative_frobenius_error": rel_fro,
    }
