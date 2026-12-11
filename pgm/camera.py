"""Pinhole camera with OpenCV-style distortion, rotations, and cameras.json I/O.

Conventions (shared across the project, see README):
- Pixel coordinates use OpenCV's convention: integer coordinates are pixel centres.
- Poses map world -> camera: x_cam = R @ X_world + t.
- dist = [k1, k2, p1, p2, k3] (OpenCV order).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def skew(v: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def rodrigues(rvec: np.ndarray) -> np.ndarray:
    """Axis-angle vector -> rotation matrix."""
    rvec = np.asarray(rvec, dtype=float)
    theta = np.linalg.norm(rvec)
    if theta < 1e-12:
        return np.eye(3) + skew(rvec)
    k = skew(rvec / theta)
    return np.eye(3) + np.sin(theta) * k + (1.0 - np.cos(theta)) * (k @ k)


def rodrigues_inv(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> axis-angle vector (robust near 0 and pi)."""
    R = np.asarray(R, dtype=float)
    cos_t = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    theta = np.arccos(cos_t)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / 2.0
    if theta < 1e-6:
        return w  # sin(theta) ~ theta, so w ~ theta * axis
    if np.pi - theta > 1e-4:
        return w * (theta / np.sin(theta))
    # theta ~ pi: axis from the symmetric part, (R + R^T)/2 = cos(t) I + (1 - cos(t)) a a^T.
    A = ((R + R.T) / 2.0 - cos_t * np.eye(3)) / (1.0 - cos_t)
    i = int(np.argmax(np.diag(A)))
    axis = A[:, i] / np.sqrt(A[i, i])
    if axis @ w < 0:  # keep the sign consistent with the (tiny) antisymmetric part
        axis = -axis
    return axis * theta


def orthonormalize(M: np.ndarray) -> np.ndarray:
    """Closest rotation matrix (Frobenius norm) to M."""
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        R = U @ np.diag([1.0, 1.0, -1.0]) @ Vt
    return R


def distort(xn: np.ndarray, dist: np.ndarray) -> np.ndarray:
    """Undistorted normalized coords (N,2) -> distorted normalized coords (N,2)."""
    k1, k2, p1, p2, k3 = dist
    x, y = xn[:, 0], xn[:, 1]
    r2 = x * x + y * y
    radial = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))
    xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
    yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
    return np.stack([xd, yd], axis=1)


def undistort(xd: np.ndarray, dist: np.ndarray, iters: int = 30) -> np.ndarray:
    """Inverse of `distort` by fixed-point iteration (same scheme as OpenCV)."""
    k1, k2, p1, p2, k3 = dist
    x, y = xd[:, 0].copy(), xd[:, 1].copy()
    for _ in range(iters):
        r2 = x * x + y * y
        radial = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))
        dx = 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
        dy = p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
        x = (xd[:, 0] - dx) / radial
        y = (xd[:, 1] - dy) / radial
    return np.stack([x, y], axis=1)


def project(X: np.ndarray, R: np.ndarray, t: np.ndarray, K: np.ndarray, dist: np.ndarray) -> np.ndarray:
    """World points (N,3) -> pixels (N,2)."""
    Xc = X @ R.T + t
    xn = Xc[:, :2] / Xc[:, 2:3]
    xd = distort(xn, dist)
    return xd @ K[:2, :2].T + K[:2, 2]


def pixels_to_normalized(uv: np.ndarray, K: np.ndarray, dist: np.ndarray) -> np.ndarray:
    """Pixels (N,2) -> undistorted normalized image coords (N,2)."""
    xd = np.linalg.solve(K[:2, :2], (uv - K[:2, 2]).T).T
    return undistort(xd, dist)


def camera_center(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    return -R.T @ t


def rotation_angle_deg(R1: np.ndarray, R2: np.ndarray) -> float:
    """Angle of the relative rotation R1^T R2, in degrees."""
    return float(np.degrees(np.linalg.norm(rodrigues_inv(R1.T @ R2))))


def load_cameras(path: str | Path) -> dict:
    """Load cameras.json with numpy arrays for K, dist, R, t."""
    data = json.loads(Path(path).read_text())
    data["K"] = np.array(data["K"], dtype=float)
    data["dist"] = np.array(data["dist"], dtype=float)
    for f in data["frames"]:
        f["R"] = np.array(f["R"], dtype=float)
        f["t"] = np.array(f["t"], dtype=float)
    return data


def save_cameras(path: str | Path, K: np.ndarray, dist: np.ndarray, W: int, H: int, frames: list[dict]) -> None:
    """Write cameras.json. Each frame needs "file", "R", "t"; extra keys are kept."""
    def plain(v):
        return v.tolist() if isinstance(v, np.ndarray) else v

    out = {
        "K": plain(np.asarray(K, dtype=float)),
        "dist": plain(np.asarray(dist, dtype=float)),
        "W": int(W),
        "H": int(H),
        "frames": [{k: plain(v) for k, v in f.items()} for f in frames],
    }
    Path(path).write_text(json.dumps(out, indent=2))
