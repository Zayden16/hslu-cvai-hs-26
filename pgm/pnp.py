"""Perspective-n-Point: linear initialisation (planar homography or DLT), RANSAC, LM refinement."""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np

from .camera import orthonormalize, pixels_to_normalized, project, rodrigues, rodrigues_inv
from .homography import homography_dlt, similarity_normalization
from .lm import levenberg_marquardt, numeric_jacobian


@dataclass
class PnPResult:
    R: np.ndarray
    t: np.ndarray
    inliers: np.ndarray  # bool mask over the input points
    rms: float  # reprojection RMS over inliers, px


def _plane_frame(X: np.ndarray, rel_tol: float = 1e-3):
    """If X is (nearly) planar return (centroid, E) with E's columns = in-plane axes + normal, else None."""
    c = X.mean(axis=0)
    _, s, Vt = np.linalg.svd(X - c)
    if s[2] > rel_tol * s[0]:
        return None
    E = Vt.T.copy()
    E[:, 2] = np.cross(E[:, 0], E[:, 1])
    return c, E


def pose_planar(X: np.ndarray, xn: np.ndarray, frame) -> tuple[np.ndarray, np.ndarray]:
    """Pose from >= 4 coplanar points via the homography plane -> normalized image."""
    c, E = frame
    local = (X - c) @ E[:, :2]
    Hm = homography_dlt(local, xn)
    lam = 2.0 / (np.linalg.norm(Hm[:, 0]) + np.linalg.norm(Hm[:, 1]))
    if Hm[2, 2] < 0:  # plane origin (centroid) in front of the camera
        lam = -lam
    r1, r2, tl = lam * Hm[:, 0], lam * Hm[:, 1], lam * Hm[:, 2]
    Rl = orthonormalize(np.column_stack([r1, r2, np.cross(r1, r2)]))
    R = Rl @ E.T
    return R, tl - R @ c


def pose_dlt(X: np.ndarray, xn: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pose from >= 6 non-coplanar points: DLT for P = [R|t] in normalized coords."""
    T3 = similarity_normalization(X)
    T2 = similarity_normalization(xn)
    Xs = X @ T3[:3, :3].T + T3[:3, 3]
    xs = xn @ T2[:2, :2].T + T2[:2, 2]
    n = len(X)
    Xh = np.column_stack([Xs, np.ones(n)])
    A = np.zeros((2 * n, 12))
    A[0::2, 0:4] = Xh
    A[0::2, 8:12] = -xs[:, :1] * Xh
    A[1::2, 4:8] = Xh
    A[1::2, 8:12] = -xs[:, 1:2] * Xh
    P = np.linalg.solve(T2, np.linalg.svd(A)[2][-1].reshape(3, 4) @ T3)
    depth = P[2] @ np.column_stack([X, np.ones(n)]).T
    if np.median(depth) < 0:
        P = -P
    U, s, Vt = np.linalg.svd(P[:, :3])
    R = U @ Vt
    scale = s.mean()
    if np.linalg.det(R) < 0:  # should not happen after the depth check, but keep R proper
        R, scale = -R, -scale
    return R, P[:, 3] / scale


def pose_linear(X: np.ndarray, xn: np.ndarray, frame=None) -> tuple[np.ndarray, np.ndarray]:
    frame = frame if frame is not None else _plane_frame(X)
    if frame is not None:
        return pose_planar(X, xn, frame)
    if len(X) < 6:
        raise ValueError("non-planar PnP needs at least 6 points")
    return pose_dlt(X, xn)


def refine_pose(R, t, X, uv, K, dist) -> tuple[np.ndarray, np.ndarray]:
    """Minimise pixel reprojection error over (rvec, t)."""
    def res(p):
        return (project(X, rodrigues(p[:3]), p[3:], K, dist) - uv).ravel()

    out = levenberg_marquardt(res, lambda p: numeric_jacobian(res, p), np.concatenate([rodrigues_inv(R), t]), max_iter=50)
    return rodrigues(out.x[:3]), out.x[3:]


def _errors(R, t, X, uv, K, dist) -> np.ndarray:
    e = project(X, R, t, K, dist) - uv
    err = np.linalg.norm(e, axis=1)
    behind = (X @ R.T + t)[:, 2] <= 0
    err[behind] = np.inf
    return err


def solve_pnp(
    X: np.ndarray,
    uv: np.ndarray,
    K: np.ndarray,
    dist: np.ndarray,
    groups: np.ndarray | None = None,
    thresh_px: float = 3.0,
    max_iters: int = 300,
    seed: int = 0,
) -> PnPResult:
    """Robust PnP.

    groups: optional label per point (e.g. marker id). RANSAC then samples whole groups
    (2 per hypothesis), so a misidentified marker is rejected as a unit.
    """
    X = np.asarray(X, dtype=float)
    uv = np.asarray(uv, dtype=float)
    xn = pixels_to_normalized(uv, K, dist)
    frame = _plane_frame(X)
    min_pts = 4 if frame is not None else 6
    if len(X) < min_pts:
        raise ValueError(f"need at least {min_pts} points, got {len(X)}")

    if groups is None:
        groups = np.arange(len(X))
    labels = np.unique(groups)
    members = [np.flatnonzero(groups == g) for g in labels]
    # Sample size: enough groups to reach min_pts even with the smallest groups,
    # and at least two groups (one small marker alone gives a weak pose).
    sizes = np.cumsum(sorted(len(m) for m in members))
    k = int(np.searchsorted(sizes, min_pts)) + 1
    k = min(max(k, 2), len(labels))

    rng = np.random.default_rng(seed)
    if math.comb(len(labels), k) <= max_iters:
        samples = itertools.combinations(range(len(labels)), k)
    else:
        samples = (rng.choice(len(labels), size=k, replace=False) for _ in range(max_iters))

    best_inl, best_score = None, -1.0
    for combo in samples:
        idx = np.concatenate([members[i] for i in combo])
        if len(idx) < min_pts:
            continue
        try:
            sub_frame = _plane_frame(X[idx]) if frame is None else frame
            if sub_frame is None and len(idx) < 6:
                continue
            R, t = pose_linear(X[idx], xn[idx], sub_frame)
        except (np.linalg.LinAlgError, ValueError):
            continue
        err = _errors(R, t, X, uv, K, dist)
        inl = err < thresh_px
        # Count inliers, break ties by lower total (truncated) error.
        score = inl.sum() - np.minimum(err, thresh_px).sum() / (thresh_px * len(X) + 1)
        if score > best_score:
            best_score, best_inl = score, inl

    if best_inl is None or best_inl.sum() < min_pts:
        raise RuntimeError("PnP RANSAC found no consistent pose")

    inl = best_inl
    for _ in range(3):  # refit on inliers, re-classify, repeat until stable
        R, t = pose_linear(X[inl], xn[inl], frame)
        R, t = refine_pose(R, t, X[inl], uv[inl], K, dist)
        new_inl = _errors(R, t, X, uv, K, dist) < thresh_px
        if new_inl.sum() < min_pts or np.array_equal(new_inl, inl):
            break
        inl = new_inl
    err = _errors(R, t, X[inl], uv[inl], K, dist)
    return PnPResult(R=R, t=t, inliers=inl, rms=float(np.sqrt(np.mean(err ** 2))))
