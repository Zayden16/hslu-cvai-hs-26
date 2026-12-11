"""Camera calibration from views of a planar target (Zhang 2000).

1. Homography per view (normalized DLT + geometric refinement).
2. Closed-form intrinsics from the image of the absolute conic, B = K^-T K^-1.
3. Closed-form extrinsics per view.
4. Linear least squares for radial distortion k1, k2.
5. Levenberg-Marquardt over all intrinsics, distortion and poses (zero skew).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .camera import distort, orthonormalize, project, rodrigues, rodrigues_inv
from .homography import estimate_homography
from .lm import levenberg_marquardt

INTRINSIC_NAMES = ["fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2", "k3"]


@dataclass
class CalibrationResult:
    K: np.ndarray
    dist: np.ndarray  # [k1, k2, p1, p2, k3]
    rvecs: list[np.ndarray]
    tvecs: list[np.ndarray]
    rms: float  # overall reprojection RMS, px
    per_view_rms: list[float]
    std: dict[str, float] = field(default_factory=dict)  # 1-sigma of intrinsics (estimated parameters only)
    K_init: np.ndarray | None = None  # closed-form estimate, before refinement


def _v(H: np.ndarray, i: int, j: int) -> np.ndarray:
    hi, hj = H[:, i], H[:, j]
    return np.array([
        hi[0] * hj[0],
        hi[0] * hj[1] + hi[1] * hj[0],
        hi[1] * hj[1],
        hi[2] * hj[0] + hi[0] * hj[2],
        hi[2] * hj[1] + hi[1] * hj[2],
        hi[2] * hj[2],
    ])


def intrinsics_from_homographies(Hs: list[np.ndarray], image_size: tuple[int, int]) -> np.ndarray:
    """Closed-form K from >= 2 homographies (zero-skew constraint added, Zhang sec. 3.1 / appendix B)."""
    W, H = image_size
    # Condition the problem: work in image coords scaled to ~[-1, 1].
    s = 2.0 / (W + H)
    N = np.array([[s, 0.0, -s * W / 2.0], [0.0, s, -s * H / 2.0], [0.0, 0.0, 1.0]])
    rows = []
    for Hm in Hs:
        Hn = N @ Hm
        Hn = Hn / np.linalg.norm(Hn)
        rows.append(_v(Hn, 0, 1))
        rows.append(_v(Hn, 0, 0) - _v(Hn, 1, 1))
    V = np.array(rows)
    # Zero skew: B12 = 0. Weighted like the other (unit-norm) rows.
    V = np.vstack([V, np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0]) * np.linalg.norm(V, axis=1).mean()])
    b = np.linalg.svd(V)[2][-1]
    B11, B12, B22, B13, B23, B33 = b
    if B11 < 0:
        B11, B12, B22, B13, B23, B33 = -b
    den = B11 * B22 - B12 * B12
    v0 = (B12 * B13 - B11 * B23) / den
    lam = B33 - (B13 * B13 + v0 * (B12 * B13 - B11 * B23)) / B11
    if den <= 0 or lam / B11 <= 0:
        raise RuntimeError(
            "closed-form calibration failed (B not positive definite): "
            "views are too similar; tilt the board more between shots"
        )
    alpha = np.sqrt(lam / B11)
    beta = np.sqrt(lam * B11 / den)
    gamma = -B12 * alpha * alpha * beta / lam
    u0 = gamma * v0 / beta - B13 * alpha * alpha / lam
    Kn = np.array([[alpha, gamma, u0], [0.0, beta, v0], [0.0, 0.0, 1.0]])
    K = np.linalg.solve(N, Kn)
    K[0, 1] = 0.0
    return K / K[2, 2]


def extrinsics_from_homography(K: np.ndarray, H: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Board pose from H ~ K [r1 r2 t] (board plane Z = 0)."""
    M = np.linalg.solve(K, H)
    lam = 2.0 / (np.linalg.norm(M[:, 0]) + np.linalg.norm(M[:, 1]))
    if M[2, 2] < 0:  # board must be in front of the camera
        lam = -lam
    r1, r2, t = lam * M[:, 0], lam * M[:, 1], lam * M[:, 2]
    R = orthonormalize(np.column_stack([r1, r2, np.cross(r1, r2)]))
    return R, t


def estimate_radial(K, obj_pts, img_pts, Rs, ts) -> tuple[float, float]:
    """Linear least squares for k1, k2 given poses (Zhang sec. 3.3)."""
    A, b = [], []
    c = K[:2, 2]
    for X, uv, R, t in zip(obj_pts, img_pts, Rs, ts):
        Xc = X @ R.T + t
        xn = Xc[:, :2] / Xc[:, 2:3]
        ideal = xn @ K[:2, :2].T + c
        r2 = np.sum(xn * xn, axis=1)
        d = ideal - c
        A.append(np.column_stack([d[:, 0] * r2, d[:, 0] * r2 * r2]))
        A.append(np.column_stack([d[:, 1] * r2, d[:, 1] * r2 * r2]))
        b.append(uv[:, 0] - ideal[:, 0])
        b.append(uv[:, 1] - ideal[:, 1])
    k = np.linalg.lstsq(np.vstack(A), np.concatenate(b), rcond=None)[0]
    return float(k[0]), float(k[1])


def _project_view(intr: np.ndarray, pose: np.ndarray, X: np.ndarray) -> np.ndarray:
    fx, fy, cx, cy = intr[:4]
    Xc = X @ rodrigues(pose[:3]).T + pose[3:]
    xd = distort(Xc[:, :2] / Xc[:, 2:3], intr[4:9])
    return np.column_stack([fx * xd[:, 0] + cx, fy * xd[:, 1] + cy])


def calibrate(
    obj_pts: list[np.ndarray],
    img_pts: list[np.ndarray],
    image_size: tuple[int, int],
    estimate_k3: bool = False,
    estimate_tangential: bool = True,
) -> CalibrationResult:
    """obj_pts: per view (N,3) board points with Z = 0 (or (N,2)); img_pts: per view (N,2) pixels."""
    if len(obj_pts) < 3:
        raise ValueError(f"need at least 3 views, got {len(obj_pts)}")
    obj_pts = [np.column_stack([X[:, :2], np.zeros(len(X))]).astype(float) for X in obj_pts]
    img_pts = [np.asarray(u, dtype=float) for u in img_pts]

    Hs = [estimate_homography(X[:, :2], uv) for X, uv in zip(obj_pts, img_pts)]
    K0 = intrinsics_from_homographies(Hs, image_size)
    poses = [extrinsics_from_homography(K0, Hm) for Hm in Hs]
    Rs = [p[0] for p in poses]
    ts = [p[1] for p in poses]
    k1, k2 = estimate_radial(K0, obj_pts, img_pts, Rs, ts)

    n_views = len(obj_pts)
    x0 = np.concatenate([
        [K0[0, 0], K0[1, 1], K0[0, 2], K0[1, 2], k1, k2, 0.0, 0.0, 0.0],
        *[np.concatenate([rodrigues_inv(R), t]) for R, t in zip(Rs, ts)],
    ])
    free = np.ones(x0.size, dtype=bool)
    if not estimate_tangential:
        free[6:8] = False
    if not estimate_k3:
        free[8] = False
    free_idx = np.flatnonzero(free)

    sizes = [2 * len(X) for X in obj_pts]
    offsets = np.concatenate([[0], np.cumsum(sizes)])
    observed = [uv.ravel() for uv in img_pts]

    def full(z):
        x = x0.copy()
        x[free_idx] = z
        return x

    def view_res(x, v):
        return _project_view(x[:9], x[9 + 6 * v: 15 + 6 * v], obj_pts[v]).ravel() - observed[v]

    def residual(z):
        x = full(z)
        return np.concatenate([view_res(x, v) for v in range(n_views)])

    col_of = {p: c for c, p in enumerate(free_idx)}

    def jacobian(z):
        # Sparse structure: intrinsics touch every view, a view's pose only its own rows.
        x = full(z)
        J = np.zeros((offsets[-1], free_idx.size))
        for p in free_idx:
            h = 1e-6 * max(1.0, abs(x[p]))
            xp, xm = x.copy(), x.copy()
            xp[p] += h
            xm[p] -= h
            if p < 9:
                for v in range(n_views):
                    J[offsets[v]:offsets[v + 1], col_of[p]] = (view_res(xp, v) - view_res(xm, v)) / (2 * h)
            else:
                v = (p - 9) // 6
                J[offsets[v]:offsets[v + 1], col_of[p]] = (view_res(xp, v) - view_res(xm, v)) / (2 * h)
        return J

    out = levenberg_marquardt(residual, jacobian, x0[free_idx], max_iter=200)
    x = full(out.x)

    # Parameter uncertainty: cov = sigma^2 (J^T J)^-1, sigma^2 = cost / dof.
    J = jacobian(out.x)
    dof = max(out.residual.size - free_idx.size, 1)
    sigma2 = out.cost / dof
    cov = np.linalg.pinv(J.T @ J) * sigma2
    std = {INTRINSIC_NAMES[p]: float(np.sqrt(cov[col_of[p], col_of[p]])) for p in free_idx if p < 9}

    K = np.array([[x[0], 0.0, x[2]], [0.0, x[1], x[3]], [0.0, 0.0, 1.0]])
    dist = x[4:9].copy()
    rvecs = [x[9 + 6 * v: 12 + 6 * v].copy() for v in range(n_views)]
    tvecs = [x[12 + 6 * v: 15 + 6 * v].copy() for v in range(n_views)]
    per_view = []
    for v in range(n_views):
        e = project(obj_pts[v], rodrigues(rvecs[v]), tvecs[v], K, dist) - img_pts[v]
        per_view.append(float(np.sqrt(np.mean(np.sum(e * e, axis=1)))))
    rms = float(np.sqrt(out.cost / (out.residual.size / 2)))
    return CalibrationResult(K=K, dist=dist, rvecs=rvecs, tvecs=tvecs, rms=rms,
                             per_view_rms=per_view, std=std, K_init=K0)
