"""Synthetic cameras and renders of planar targets for tests."""
from __future__ import annotations

import cv2
import numpy as np

from pgm.camera import project, undistort

W, H = 1280, 960
K = np.array([[1200.0, 0.0, 650.3], [0.0, 1195.0, 471.8], [0.0, 0.0, 1.0]])
DIST = np.array([-0.15, 0.08, 0.0008, -0.0005, 0.0])


def look_at(C, target, up) -> tuple[np.ndarray, np.ndarray]:
    """World -> camera pose for a camera at C looking at target (image y points down)."""
    C, target, up = (np.asarray(v, float) for v in (C, target, up))
    f = target - C
    f /= np.linalg.norm(f)
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    d = np.cross(f, r)
    R = np.stack([r, d, f])
    return R, -R @ C


class PlaneRenderer:
    """Renders the plane Z = 0 of a camera's world frame, textured with a printed page."""

    def __init__(self, K=K, dist=DIST, size=(W, H), supersample: int = 2):
        self.size = size
        s = supersample
        self.s = s
        us, vs = np.meshgrid(np.arange(size[0] * s), np.arange(size[1] * s))
        uv = np.stack([(us.ravel() + 0.5) / s - 0.5, (vs.ravel() + 0.5) / s - 0.5], axis=1)
        xd = np.linalg.solve(K[:2, :2], (uv - K[:2, 2]).T).T
        xn = undistort(xd, dist)
        self.rays = np.column_stack([xn, np.ones(len(xn))])  # camera frame

    def render(self, page: np.ndarray, px_per_mm: float, world_to_page_mm, R, t, rng,
               background: int = 70, noise: float = 2.0) -> np.ndarray:
        """world_to_page_mm(X, Y) -> (page x mm, page y mm); returns a BGR image."""
        C = -R.T @ t
        d = self.rays @ R  # world directions (R^T applied to each ray)
        lam = -C[2] / d[:, 2]
        P = C + lam[:, None] * d
        px, py = world_to_page_mm(P[:, 0], P[:, 1])
        mx = (px * px_per_mm - 0.5).astype(np.float32)
        my = (py * px_per_mm - 0.5).astype(np.float32)
        mx[lam <= 0] = -1e6
        shape = (self.size[1] * self.s, self.size[0] * self.s)
        img = cv2.remap(page, mx.reshape(shape), my.reshape(shape), cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=background)
        img = cv2.resize(img, self.size, interpolation=cv2.INTER_AREA).astype(np.float32)
        img = cv2.GaussianBlur(img, (0, 0), 0.6) + rng.normal(0, noise, img.shape)
        return cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def random_board_views(n: int, board_w: float, board_h: float, rng) -> list[tuple[np.ndarray, np.ndarray]]:
    """Camera poses viewing the printed side of a board whose frame has x right, y down (camera at Z < 0)."""
    center = np.array([board_w / 2, board_h / 2, 0.0])
    poses = []
    while len(poses) < n:
        tilt = np.radians(rng.uniform(10, 45))
        az = rng.uniform(0, 2 * np.pi)
        dist = rng.uniform(330, 430)
        direction = np.array([np.sin(tilt) * np.cos(az), np.sin(tilt) * np.sin(az), -np.cos(tilt)])
        target = center + np.array([rng.uniform(-40, 40), rng.uniform(-30, 30), 0.0])
        roll = rng.uniform(-0.4, 0.4)
        up = np.array([np.sin(roll), -np.cos(roll), 0.0])
        R, t = look_at(target + dist * direction, target, up)
        corners = np.array([[0, 0, 0], [board_w, 0, 0], [board_w, board_h, 0], [0, board_h, 0]], float)
        uv = project(corners, R, t, K, DIST)
        inside = (uv[:, 0] > -100) & (uv[:, 0] < W + 100) & (uv[:, 1] > -100) & (uv[:, 1] < H + 100)
        if inside.all():
            poses.append((R, t))
    return poses


def synthetic_calibration_data(n_views: int, rng, noise_px: float = 0.2):
    """Board corners (9x6 board of 28 mm squares) projected into random views, with pixel noise."""
    gx, gy = np.meshgrid(np.arange(1, 9) * 28.0, np.arange(1, 6) * 28.0)
    board = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)])
    poses = random_board_views(n_views, 9 * 28.0, 6 * 28.0, rng)
    obj, img = [], []
    for R, t in poses:
        uv = project(board, R, t, K, DIST) + rng.normal(0, noise_px, (len(board), 2))
        obj.append(board)
        img.append(uv)
    return obj, img, poses
