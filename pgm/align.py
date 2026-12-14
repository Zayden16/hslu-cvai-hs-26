"""Similarity alignment of two pose sets (Umeyama) and pose comparison.

A similarity transform maps points of frame A into frame B:  X_B = s * Ra @ X_A + ta.
It is used to bring COLMAP's arbitrary frame (any scale, origin, orientation) into our
metric marker-mat frame (mm, Z up), using camera centres that both pose sets share.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .camera import camera_center, rotation_angle_deg


@dataclass
class Similarity:
    s: float
    R: np.ndarray
    t: np.ndarray

    def points(self, X: np.ndarray) -> np.ndarray:
        """Map points (N,3) from frame A to frame B."""
        return self.s * np.asarray(X, float) @ self.R.T + self.t

    def pose(self, R: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Map a world -> camera pose given in frame A to one in frame B.

        x_cam = R X_A + t with X_A = Ra^T (X_B - ta) / s. Scaling the camera frame by s as well
        (so that it is in B's units) gives x_cam' = R Ra^T X_B + (s t - R Ra^T ta).
        """
        R_new = R @ self.R.T
        return R_new, self.s * np.asarray(t, float) - R_new @ self.t

    def inverse(self) -> "Similarity":
        Ri = self.R.T
        return Similarity(1.0 / self.s, Ri, -Ri @ self.t / self.s)


def umeyama(src: np.ndarray, dst: np.ndarray, with_scale: bool = True) -> Similarity:
    """Least-squares similarity with dst ~ s R src + t (Umeyama, TPAMI 1991). Needs >= 3 points."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    if src.shape != dst.shape or src.ndim != 2 or len(src) < 3:
        raise ValueError("need two (N,d) arrays with N >= 3")
    mu_s, mu_d = src.mean(0), dst.mean(0)
    a, b = src - mu_s, dst - mu_d
    cov = b.T @ a / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(src.shape[1])
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:  # avoid a reflection
        S[-1, -1] = -1.0
    R = U @ S @ Vt
    var_s = (a ** 2).sum() / len(src)
    s = float(np.trace(np.diag(D) @ S) / var_s) if with_scale else 1.0
    return Similarity(s, R, mu_d - s * R @ mu_s)


def umeyama_trimmed(src: np.ndarray, dst: np.ndarray, k: float = 3.0, min_mm: float = 5.0,
                    with_scale: bool = True) -> tuple[Similarity, np.ndarray]:
    """Umeyama, then refit once without points whose residual exceeds max(k * median, min_mm).

    Returns the similarity and a boolean mask of the points that were kept.
    """
    sim = umeyama(src, dst, with_scale)
    res = np.linalg.norm(sim.points(src) - dst, axis=1)
    keep = res <= max(k * np.median(res), min_mm)
    if keep.sum() >= 3 and not keep.all():
        sim = umeyama(src[keep], dst[keep], with_scale)
    else:
        keep = np.ones(len(src), bool)
    return sim, keep


def centers(frames: list[dict]) -> np.ndarray:
    return np.array([camera_center(f["R"], f["t"]) for f in frames]).reshape(-1, 3)


def shared_frames(a: list[dict], b: list[dict]) -> tuple[list[dict], list[dict]]:
    """Frames of a and b with the same "file", in the same order."""
    by_file = {f["file"]: f for f in b}
    pairs = [(f, by_file[f["file"]]) for f in a if f["file"] in by_file]
    return [p[0] for p in pairs], [p[1] for p in pairs]


def pose_errors(ref: list[dict], est: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Per frame rotation difference (deg) and camera centre distance (in world units) of matched frames."""
    rot = np.array([rotation_angle_deg(r["R"], e["R"]) for r, e in zip(ref, est)])
    dc = np.linalg.norm(centers(ref) - centers(est), axis=1)
    return rot, dc
