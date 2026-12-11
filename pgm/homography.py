"""Plane-to-image homographies (normalized DLT + geometric refinement), H&Z ch. 4."""
from __future__ import annotations

import numpy as np

from .lm import levenberg_marquardt, numeric_jacobian


def similarity_normalization(p: np.ndarray) -> np.ndarray:
    """Hartley normalization: centroid to origin, mean distance sqrt(d). Returns (d+1)x(d+1) T."""
    d = p.shape[1]
    c = p.mean(axis=0)
    mean_dist = np.mean(np.linalg.norm(p - c, axis=1))
    s = np.sqrt(d) / max(mean_dist, 1e-12)
    T = np.eye(d + 1)
    T[:d, :d] *= s
    T[:d, d] = -s * c
    return T


def apply_h(H: np.ndarray, p: np.ndarray) -> np.ndarray:
    q = p @ H[:, :2].T + H[:, 2]
    return q[:, :2] / q[:, 2:3]


def homography_dlt(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """H with dst ~ H @ src from N >= 4 correspondences (N,2). Normalized so ||H|| = 1."""
    if len(src) < 4:
        raise ValueError("homography needs at least 4 points")
    Ts, Td = similarity_normalization(src), similarity_normalization(dst)
    s = src @ Ts[:2, :2].T + Ts[:2, 2]
    d = dst @ Td[:2, :2].T + Td[:2, 2]
    n = len(s)
    A = np.zeros((2 * n, 9))
    A[0::2, 0:2] = s
    A[0::2, 2] = 1.0
    A[0::2, 6:8] = -d[:, :1] * s
    A[0::2, 8] = -d[:, 0]
    A[1::2, 3:5] = s
    A[1::2, 5] = 1.0
    A[1::2, 6:8] = -d[:, 1:2] * s
    A[1::2, 8] = -d[:, 1]
    Hn = np.linalg.svd(A)[2][-1].reshape(3, 3)
    H = np.linalg.solve(Td, Hn @ Ts)
    return H / np.linalg.norm(H)


def refine_homography(H: np.ndarray, src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Minimise reprojection error in dst (maximum-likelihood H under image noise)."""
    i = int(np.argmax(np.abs(H.ravel())))  # fix the largest entry to remove the scale freedom
    H = H / H.ravel()[i]
    free = np.ones(9, dtype=bool)
    free[i] = False

    def unpack(z):
        h = H.ravel().copy()
        h[free] = z
        return h.reshape(3, 3)

    def res(z):
        return (apply_h(unpack(z), src) - dst).ravel()

    out = levenberg_marquardt(res, lambda z: numeric_jacobian(res, z), H.ravel()[free], max_iter=50)
    Hr = unpack(out.x)
    return Hr / np.linalg.norm(Hr)


def estimate_homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    return refine_homography(homography_dlt(src, dst), src, dst)
