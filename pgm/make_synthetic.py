"""Synthetic dataset in the same layout as data/bread, with known ground truth.

    python -m pgm.make_synthetic data/synth                 # 57 photos at half resolution
    python -m pgm.make_synthetic data/synth_small --scale 0.25 --n 24

The scene copies the real capture: a bread roll (~10 cm wide, ~6 cm tall, with a cut on top)
on an iPad Pro 11" that shows the marker ring (targets/marker_mat_ipad.json), lying on a dark
tyre on a brown floor. A lamp casts a shadow and a glare on the screen. 57 cameras on three
height rings look at it from ~270 mm; three of them are held rotated, like IMG_1114/1115/1119.

Writes into the dataset folder:
  images/SYN_0001.jpg ...  rendered photos (portrait, like the iPhone)
  calib.json               a deliberately imperfect calibration (fx -2.5 %, cy +18 px, k1/k2 off)
  cameras.json             "our" poses: pgm.estimate_poses run on the rendered photos
  colmap/sparse_txt/       a COLMAP-style text model of all photos in an arbitrary frame and scale
  truth/cameras.json       true intrinsics and poses of all photos
  truth/masks/*.png        true object masks (255 = bread)
  truth/shape.json         bread shape parameters (BreadShape)

Pixel convention as everywhere else: OpenCV, integer = pixel centre.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from . import estimate_poses
from .align import Similarity
from .camera import camera_center, project, rodrigues, save_cameras, undistort
from .colmap_io import ColmapCamera, ColmapImage, ColmapModel, ColmapPoints, rotmat_to_qvec, write_model_txt
from .targets import MarkerMat, render_mat_page

FULL_SIZE = (3024, 4032)  # iPhone main camera, portrait (W, H)
K_TRUE = np.array([[2937.0, 0.0, 1511.5], [0.0, 2939.0, 2015.5], [0.0, 0.0, 1.0]])
DIST_TRUE = np.array([0.03, -0.08, 0.0, 0.0, 0.0])
# "Our" calibration: about as far off as the real one seems to be (fx 2863 vs. COLMAP's 2937).
K_OURS = np.array([[2863.6, 0.0, 1511.8], [0.0, 2860.0, 2033.7], [0.0, 0.0, 1.0]])
DIST_OURS = np.array([0.06, -0.15, 0.0, 0.0, 0.0])

IPAD_BODY_MM = (247.6, 178.5)  # iPad Pro 11" (3rd gen) outline; the screen comes from the mat JSON
GROUND_Z = -6.0  # the iPad's thickness: tyre and floor lie this far below the screen
TYRE_RADIUS = 330.0
LIGHT = np.array([-0.35, 0.25, 0.90]) / np.linalg.norm([-0.35, 0.25, 0.90])  # towards the lamp


def _waves(n: int, kmin: float, kmax: float, dim: int, seed: int):
    rng = np.random.default_rng(seed)
    k = rng.normal(size=(n, dim))
    k *= (rng.uniform(kmin, kmax, n) / np.linalg.norm(k, axis=1))[:, None]
    return k, rng.uniform(0, 2 * np.pi, n)


_TEX3 = _waves(16, 0.4, 2.2, 3, 11)  # bread surface texture, wavelengths ~3-15 mm
_TEX2 = _waves(12, 0.05, 0.6, 2, 12)  # floor / tyre texture


def wave_noise(p: np.ndarray, waves) -> np.ndarray:
    """Smooth deterministic pseudo-noise, roughly in [-1, 1]."""
    k, phase = waves
    return np.sin(p @ k.T + phase).sum(axis=1) / np.sqrt(len(phase)) * 0.7


def smoothstep(u: np.ndarray) -> np.ndarray:
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


# ---------------------------------------------------------------- bread shape

@dataclass
class BreadShape:
    """Implicit bread roll: f(p) < 0 inside, cut off at the screen (z >= 0). Millimetres.

    A bumpy ellipsoid around (0, 0, z0) with semi-axes a, b, c, minus a cut ("groove") along
    the top. The groove is a concavity that a visual hull cannot recover.
    """
    a: float = 50.0
    b: float = 42.0
    c: float = 48.0
    z0: float = 12.0
    bump: float = 0.035
    groove_depth: float = 0.16
    groove_width: float = 5.0
    groove_angle_deg: float = 30.0
    groove_z: float = 35.0

    @property
    def axes(self) -> np.ndarray:
        return np.array([self.a, self.b, self.c])

    @property
    def center(self) -> np.ndarray:
        return np.array([0.0, 0.0, self.z0])

    @property
    def rho(self) -> float:
        """The surface lies inside the ellipsoid scaled by rho (bumps included)."""
        return 1.0 + 1.6 * self.bump + 0.01

    def lipschitz(self) -> float:
        """Upper bound of |grad f| per mm (for safe sphere tracing)."""
        g_groove = self.groove_depth * (0.86 / self.groove_width + 1.5 / 15.0)
        return 1.0 / min(self.a, self.b, self.c) + self.bump * 0.3 + g_groove

    def _groove_d(self, p: np.ndarray) -> np.ndarray:
        ang = np.radians(self.groove_angle_deg)
        return -np.sin(ang) * p[:, 0] + np.cos(ang) * p[:, 1]

    def groove(self, p: np.ndarray, width_scale: float = 1.0) -> np.ndarray:
        d = self._groove_d(p) / (self.groove_width * width_scale)
        return np.exp(-d * d) * smoothstep((p[:, 2] - self.groove_z) / 15.0)

    def f(self, p: np.ndarray) -> np.ndarray:
        x, y, z = p[:, 0], p[:, 1], p[:, 2]
        q = np.sqrt((x / self.a) ** 2 + (y / self.b) ** 2 + ((z - self.z0) / self.c) ** 2)
        bump = self.bump * (np.sin(0.11 * x + 0.7) * np.sin(0.13 * y + 1.1)
                            + 0.6 * np.sin(0.09 * (x + y) + 0.17 * z + 0.2))
        return q - 1.0 - bump + self.groove_depth * self.groove(p)

    def inside(self, p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, float).reshape(-1, 3)
        return (self.f(p) < 0) & (p[:, 2] >= 0)

    def normal(self, p: np.ndarray, h: float = 0.05) -> np.ndarray:
        g = np.empty_like(p)
        for i in range(3):
            e = np.zeros(3)
            e[i] = h
            g[:, i] = self.f(p + e) - self.f(p - e)
        return g / np.linalg.norm(g, axis=1, keepdims=True)

    def albedo(self, p: np.ndarray) -> np.ndarray:
        """Linear RGB in [0, 1]: golden crust, darker on top, light crumb inside the cut."""
        t = smoothstep((p[:, 2] - 15.0) / 40.0)[:, None]
        col = (1 - t) * np.array([0.72, 0.48, 0.24]) + t * np.array([0.52, 0.30, 0.12])
        col = col * (1.0 + 0.12 * wave_noise(p, _TEX3))[:, None]
        g = self.groove(p, 0.8)[:, None]
        return np.clip(col * (1 - g) + g * np.array([0.88, 0.78, 0.58]), 0, 1)

    def surface_points(self, n: int, rng) -> np.ndarray:
        """About n points on the surface (z >= 0.5 mm): bisection along rays from the centre."""
        u = rng.normal(size=(n, 3))
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        lo, hi = np.zeros(n), np.full(n, 2.0 * self.axes.max())
        for _ in range(40):
            mid = (lo + hi) / 2
            out = self.f(self.center + mid[:, None] * u) > 0
            hi = np.where(out, mid, hi)
            lo = np.where(out, lo, mid)
        P = self.center + hi[:, None] * u
        return P[P[:, 2] >= 0.5]

    def ellipsoid_interval(self, o: np.ndarray, d: np.ndarray, rho: float):
        """Ray (o + s d) vs. the ellipsoid scaled by rho: (s_in, s_out, hit)."""
        o2 = (o - self.center) / self.axes
        d2 = d / self.axes
        A = (d2 * d2).sum(-1)
        B = 2 * (o2 * d2).sum(-1)
        Cq = (o2 * o2).sum(-1) - rho * rho
        disc = B * B - 4 * A * Cq
        hit = disc > 0
        sq = np.sqrt(np.where(hit, disc, 0.0))
        return (-B - sq) / (2 * A), (-B + sq) / (2 * A), hit

    def trace(self, C: np.ndarray, d: np.ndarray, s_max: np.ndarray, eps: float = 1e-4,
              max_iter: int = 600) -> np.ndarray:
        """Distance along each ray (C + s d, |d| = 1) to the bread, inf if missed (sphere tracing).

        Rays that graze the surface converge slowly; those still running at the end count as hits
        if they are within ~0.1 mm of the surface, so silhouettes are not eroded.
        """
        s_in, s_out, hit = self.ellipsoid_interval(C[None, :], d, self.rho)
        s_in = np.maximum(s_in, 0.0)
        s_out = np.minimum(s_out, s_max)
        ids = np.nonzero(hit & (s_out > s_in))[0]
        s, s_end = s_in[ids], s_out[ids]
        result = np.full(len(d), np.inf)
        L = 1.2 * self.lipschitz()
        fv = np.zeros(0)
        for _ in range(max_iter):
            if ids.size == 0:
                break
            fv = self.f(C + s[:, None] * d[ids])
            done = fv < eps
            result[ids[done]] = s[done]
            s = s + fv / L
            keep = ~done & (s <= s_end)
            ids, s, s_end, fv = ids[keep], s[keep], s_end[keep], fv[keep]
        near = fv < 2e-3
        result[ids[near]] = s[near]
        return result

    def shadow(self, P: np.ndarray, light: np.ndarray) -> np.ndarray:
        """Soft shadow amount (0..1) of the bread on points P, using the plain ellipsoid."""
        o2 = (P - self.center) / self.axes
        d2 = light / self.axes
        dd = d2 @ d2
        along = -(o2 @ d2) / dd  # ray parameter of the closest approach to the centre
        dmin2 = (o2 * o2).sum(1) - (o2 @ d2) ** 2 / dd
        dmin = np.sqrt(np.maximum(dmin2, 0.0))
        return smoothstep((1.04 - dmin) / 0.12) * (along > 0)

    def to_json(self, path: Path) -> None:
        path.write_text(json.dumps({"kind": "bread_shape", **asdict(self)}, indent=2))

    @staticmethod
    def from_json(path: str | Path) -> "BreadShape":
        d = json.loads(Path(path).read_text())
        d.pop("kind", None)
        return BreadShape(**d)


# ---------------------------------------------------------------- scene and renderer

class Scene:
    def __init__(self, shape: BreadShape, mat: MarkerMat, screen_px_per_mm: float = 2388 / 229.76):
        self.shape = shape
        self.mat = mat
        self.ppm = screen_px_per_mm
        self.page = render_mat_page(mat, screen_px_per_mm, caption=False).astype(np.float32) / 255.0
        self.screen_half = np.array(mat.paper_mm) / 2
        self.body_half = np.array(IPAD_BODY_MM) / 2

    def screen_value(self, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        """Grey value of the marker page at mat coordinates (bilinear)."""
        px = (self.screen_half[0] + X) * self.ppm - 0.5
        py = (self.screen_half[1] - Y) * self.ppm - 0.5
        h, w = self.page.shape
        x0 = np.clip(np.floor(px).astype(int), 0, w - 2)
        y0 = np.clip(np.floor(py).astype(int), 0, h - 2)
        fx = np.clip(px - x0, 0, 1)
        fy = np.clip(py - y0, 0, 1)
        p = self.page
        top = p[y0, x0] * (1 - fx) + p[y0, x0 + 1] * fx
        bot = p[y0 + 1, x0] * (1 - fx) + p[y0 + 1, x0 + 1] * fx
        return top * (1 - fy) + bot * fy

    @staticmethod
    def ground_rgb(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        n = wave_noise(np.column_stack([X, Y]), _TEX2)[:, None]
        r = np.hypot(X, Y)
        rubber = np.array([0.10, 0.09, 0.085]) * (0.8 + 0.25 * n)
        tread = (r > 250) & (np.sin(np.arctan2(Y, X) * 90) > 0.6)
        rubber[tread] *= 0.55
        plank = np.floor(Y / 90.0)
        tint = (np.sin(plank * 12.9898) * 43758.5453) % 1.0
        floor = np.array([0.46, 0.30, 0.17]) * (0.8 + 0.35 * tint)[:, None] * (0.9 + 0.12 * n)
        return np.where((r < TYRE_RADIUS)[:, None], rubber, floor)

    def shade(self, C: np.ndarray, d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Colours (M,3) and bread hits (M,) for unit rays C + s d."""
        M = len(d)
        rgb = np.empty((M, 3))
        dz = d[:, 2]
        down = dz < -1e-9
        s_plane = np.full(M, np.inf)
        s_plane[down] = -C[2] / dz[down]
        s_bread = self.shape.trace(C, d, s_plane)
        bread = np.isfinite(s_bread)

        if bread.any():
            P = C + s_bread[bread, None] * d[bread]
            n = self.shape.normal(P)
            lam = np.clip(n @ LIGHT, 0, None)
            rgb[bread] = self.shape.albedo(P) * (0.32 + 0.78 * lam)[:, None]

        rest = ~bread & down
        P0 = C + s_plane[rest, None] * d[rest]
        on_body = (np.abs(P0[:, 0]) <= self.body_half[0]) & (np.abs(P0[:, 1]) <= self.body_half[1])
        on_screen = on_body & (np.abs(P0[:, 0]) <= self.screen_half[0]) & (np.abs(P0[:, 1]) <= self.screen_half[1])
        # Glass: emissive screen (or black bezel) + the lamp's mirror reflection + a little sheen.
        refl = d[rest] * np.array([1.0, 1.0, -1.0])
        glare = 0.9 * np.clip(refl @ LIGHT, 0, None) ** 60 + 0.03
        shadow = self.shape.shadow(P0, LIGHT)
        screen = self.screen_value(P0[:, 0], P0[:, 1])[:, None] * np.array([0.90, 0.92, 0.95])
        screen = screen * (1 - 0.18 * shadow)[:, None]
        bezel = np.full((len(P0), 3), 0.05) * (1 - 0.5 * shadow)[:, None]
        glass = np.where(on_screen[:, None], screen, bezel) + glare[:, None]

        ground_idx = np.nonzero(rest)[0][~on_body]
        sg = (GROUND_Z - C[2]) / dz[ground_idx]
        Pg = C + sg[:, None] * d[ground_idx]
        sh_g = self.shape.shadow(Pg, LIGHT)
        ground = self.ground_rgb(Pg[:, 0], Pg[:, 1]) * (0.95 - 0.5 * sh_g)[:, None]

        body_idx = np.nonzero(rest)[0][on_body]
        rgb[body_idx] = glass[on_body]
        rgb[ground_idx] = ground
        sky = ~bread & ~down
        rgb[sky] = np.array([0.56, 0.54, 0.50]) * (0.9 + 0.1 * np.clip(dz[sky], 0, 1))[:, None]
        return rgb, bread


def camera_dirs(K: np.ndarray, dist: np.ndarray, size: tuple[int, int], ss: int) -> np.ndarray:
    """Unit ray directions in the camera frame for an ss x ss supersampled pixel grid, row-major."""
    W, H = size
    us = (np.arange(W * ss) + 0.5) / ss - 0.5
    vs = (np.arange(H * ss) + 0.5) / ss - 0.5
    out = np.empty((W * ss * H * ss, 3), np.float32)
    rows = max(1, 2_000_000 // (W * ss))
    for r0 in range(0, H * ss, rows):
        u, v = np.meshgrid(us, vs[r0:r0 + rows])
        xd = np.column_stack([(u.ravel() - K[0, 2]) / K[0, 0], (v.ravel() - K[1, 2]) / K[1, 1]])
        xn = undistort(xd, dist, iters=15)
        d = np.column_stack([xn, np.ones(len(xn))])
        out[r0 * W * ss:(r0 + len(v)) * W * ss] = d / np.linalg.norm(d, axis=1, keepdims=True)
    return out


def motion_kernel(length: float, angle_deg: float) -> np.ndarray:
    """Normalised line kernel: camera shake during the exposure."""
    n = int(np.ceil(length)) | 1
    k = np.zeros((n, n), np.float32)
    c = (n - 1) / 2
    dx, dy = np.cos(np.radians(angle_deg)) * length / 2, np.sin(np.radians(angle_deg)) * length / 2
    cv2.line(k, (round(c - dx), round(c - dy)), (round(c + dx), round(c + dy)), 1.0, 1, cv2.LINE_AA)
    return k / k.sum()


def render(scene: Scene, dirs_cam: np.ndarray, R: np.ndarray, t: np.ndarray, size: tuple[int, int], ss: int,
           rng, blur_px: float = 0.7, noise: float = 0.006, shake_px: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Render one view: (BGR uint8 image, bread mask bool). shake_px adds motion blur of that length."""
    W, H = size
    C = camera_center(R, t)
    N = len(dirs_cam)
    rgb = np.empty((N, 3), np.float32)
    hit = np.empty(N, np.float32)
    chunk = 1_000_000
    for i in range(0, N, chunk):
        d = dirs_cam[i:i + chunk].astype(float) @ R  # camera -> world directions (R^T d per row)
        c, b = scene.shade(C, d)
        rgb[i:i + chunk] = c
        hit[i:i + chunk] = b
    img = rgb.reshape(H, ss, W, ss, 3).mean(axis=(1, 3))
    mask = hit.reshape(H, ss, W, ss).mean(axis=(1, 3)) >= 0.5
    if blur_px > 0:
        img = cv2.GaussianBlur(img, (0, 0), blur_px)
    if shake_px >= 1.5:
        img = cv2.filter2D(img, -1, motion_kernel(shake_px, rng.uniform(0, 180)), borderType=cv2.BORDER_REFLECT)
    img = img + rng.normal(0, noise, img.shape)
    bgr = np.clip(img[:, :, ::-1] * 255 + 0.5, 0, 255).astype(np.uint8)
    return bgr, mask


# ---------------------------------------------------------------- cameras

def look_at(C, target, up) -> tuple[np.ndarray, np.ndarray]:
    """World -> camera pose for a camera at C looking at target (image x right, y down)."""
    C, target, up = (np.asarray(v, float) for v in (C, target, up))
    f = target - C
    f /= np.linalg.norm(f)
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    R = np.stack([r, np.cross(f, r), f])
    return R, -R @ C


def roll(R: np.ndarray, deg: float) -> np.ndarray:
    """Rotate the camera about its viewing axis (the photo looks rotated by -deg)."""
    a = np.radians(deg)
    Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    return Rz @ R


def ring_poses(n: int, rng) -> tuple[list[tuple[np.ndarray, np.ndarray]], dict[int, float]]:
    """n handheld camera poses on three rings (~28, 45, 62 deg) around the object, ~270 mm away.

    Returns the poses and {index: roll} for the photos held differently.
    """
    sizes = [n // 3 + (i < n % 3) for i in range(3)]
    poses = []
    for ring, (elev, m) in enumerate(zip((28.0, 45.0, 62.0), sizes)):
        for k in range(m):
            az = np.radians(360.0 * k / m + 9.0 * ring + rng.uniform(-4, 4))
            el = np.radians(elev + rng.uniform(-3, 3))
            dist = rng.uniform(255, 290)
            target = np.array([rng.uniform(-6, 6), rng.uniform(-6, 6), rng.uniform(18, 28)])
            C = target + dist * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
            R, _ = look_at(C, target, [0, 0, 1])
            R = roll(R, rng.uniform(-4, 4))
            poses.append((R, -R @ C))
    rolled = {n - 7: 180.0, n - 6: 90.0, n - 2: -90.0} if n >= 8 else {}
    for i, deg in rolled.items():
        R, t = poses[i]
        C = camera_center(R, t)
        R = roll(R, deg)
        poses[i] = (R, -R @ C)
    return poses, rolled


# ---------------------------------------------------------------- fake COLMAP

def fake_colmap(shape: BreadShape, scene: Scene, names: list[str], poses, K: np.ndarray, dist: np.ndarray,
                size: tuple[int, int], rng) -> tuple[ColmapModel, Similarity]:
    """A COLMAP-like reconstruction: slightly noisy poses and points, in a random similarity frame.

    Returns the model and the similarity world (mm) -> COLMAP frame that was used.
    """
    W, H = size
    sim = Similarity(float(rng.uniform(0.003, 0.006)), rodrigues(rng.normal(size=3)), rng.normal(0, 1.5, 3))
    K_col = K.copy()
    K_col[0, 0] *= 1.0005
    K_col[1, 1] *= 0.9997

    # Noisy metric poses (COLMAP is accurate, but not perfect; its own reprojection error stays ~1 px).
    noisy = []
    for R, t in poses:
        Rn = rodrigues(rng.normal(0, np.radians(0.015), 3)) @ R
        Cn = camera_center(R, t) + rng.normal(0, 0.1, 3)
        noisy.append((Rn, -Rn @ Cn))

    # 3D points: bread surface, marker cells on the screen, tyre and floor.
    Pb = shape.surface_points(3000, rng)
    nb = shape.normal(Pb)
    mk = []
    for c in scene.mat.corners_world().values():
        lo, hi = c[:, :2].min(0), c[:, :2].max(0)
        mk.append(np.column_stack([rng.uniform(lo[0], hi[0], 40), rng.uniform(lo[1], hi[1], 40), np.zeros(40)]))
    Pm = np.vstack(mk)
    r, a = rng.uniform(140, 450, 1500), rng.uniform(0, 2 * np.pi, 1500)
    Pg = np.column_stack([r * np.cos(a), r * np.sin(a), np.full(1500, GROUND_Z)])
    Pg = Pg[(np.abs(Pg[:, 0]) > IPAD_BODY_MM[0] / 2) | (np.abs(Pg[:, 1]) > IPAD_BODY_MM[1] / 2)]
    X = np.vstack([Pb, Pm, Pg])
    normals = np.vstack([nb, np.tile([0.0, 0.0, 1.0], (len(Pm) + len(Pg), 1))])
    rgb = np.vstack([shape.albedo(Pb), np.full((len(Pm), 3), 0.3), scene.ground_rgb(Pg[:, 0], Pg[:, 1])])
    on_bread = np.arange(len(X)) < len(Pb)
    X_est = X + rng.normal(0, 0.05, X.shape)  # what COLMAP would triangulate

    n_obs = np.zeros(len(X), int)
    per_image = []
    for (R, t), (Rn, tn) in zip(poses, noisy):
        C = camera_center(R, t)
        Xc = X @ R.T + t
        uv = project(X, R, t, K, dist) + rng.normal(0, 0.3, (len(X), 2))
        vis = (Xc[:, 2] > 1) & (uv[:, 0] > 0) & (uv[:, 0] < W - 1) & (uv[:, 1] > 0) & (uv[:, 1] < H - 1)
        vis &= ((C - X) * normals).sum(1) > 0
        # Points on the planes hidden behind (or under) the bread.
        dirs = (C - X) / np.linalg.norm(C - X, axis=1, keepdims=True)
        _, s_out, hit = shape.ellipsoid_interval(X, dirs, 1.0)
        vis &= on_bread | ~(hit & (s_out > 0))
        vis &= rng.random(len(X)) < 0.8  # matching misses some
        idx = np.nonzero(vis)[0]
        per_image.append((idx, uv[idx]))
        n_obs[idx] += 1
    keep = n_obs >= 2
    images = {}
    new_id = np.full(len(X), -1, np.int64)
    new_id[keep] = np.arange(1, keep.sum() + 1)

    image_ids = rng.permutation(len(names)) + 1  # COLMAP numbers images in registration order
    err_sum = np.zeros(len(X))
    err_n = np.zeros(len(X))
    for k, (name, (Rn, tn), (idx, uv)) in enumerate(zip(names, noisy, per_image)):
        idx_k = idx[keep[idx]]
        uv_k = uv[keep[idx]]
        e = np.linalg.norm(project(X_est[idx_k], Rn, tn, K_col, dist) - uv_k, axis=1)
        np.add.at(err_sum, idx_k, e)
        np.add.at(err_n, idx_k, 1)
        extra = rng.uniform([0, 0], [W, H], (25, 2))  # unmatched keypoints (POINT3D_ID = -1)
        xys = np.vstack([uv_k + 0.5, extra + 0.5])  # COLMAP pixel centres are at +0.5
        pids = np.concatenate([new_id[idx_k], np.full(len(extra), -1)])
        Rc, tc = sim.pose(Rn, tn)
        images[int(image_ids[k])] = ColmapImage(int(image_ids[k]), rotmat_to_qvec(Rc), tc, 1, name, xys, pids)
    images = dict(sorted(images.items()))
    points = ColmapPoints(new_id[keep], sim.points(X_est[keep]),
                          np.clip(rgb[keep] * 255 + 0.5, 0, 255).astype(np.uint8),
                          err_sum[keep] / np.maximum(err_n[keep], 1))
    cam = ColmapCamera.from_opencv(1, K_col, dist, W, H)
    return ColmapModel({1: cam}, images, points), sim


# ---------------------------------------------------------------- main

def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path, help="dataset folder to create, e.g. data/synth")
    ap.add_argument("--n", type=int, default=57, help="number of photos")
    ap.add_argument("--scale", type=float, default=0.5, help="image size relative to 3024x4032")
    ap.add_argument("--ss", type=int, default=2, help="supersampling per axis (anti-aliasing)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shaky", type=float, default=0.35, help="fraction of photos with strong camera shake")
    ap.add_argument("--mat", type=Path, default=Path("targets/marker_mat_ipad.json"))
    ap.add_argument("--no-poses", action="store_true", help="skip running estimate_poses (no cameras.json)")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)

    if (a.out / "images").exists() and not a.overwrite:
        raise SystemExit(f"{a.out}/images exists; pass --overwrite to replace it")
    rng = np.random.default_rng(a.seed)
    size = (round(FULL_SIZE[0] * a.scale), round(FULL_SIZE[1] * a.scale))
    K = estimate_poses.scale_intrinsics(K_TRUE, FULL_SIZE, size)
    shape = BreadShape()
    scene = Scene(shape, MarkerMat.load(a.mat))
    poses, rolled = ring_poses(a.n, rng)
    names = [f"SYN_{i + 1:04d}.jpg" for i in range(a.n)]

    for sub in ("images", "truth/masks", "colmap/sparse_txt"):
        (a.out / sub).mkdir(parents=True, exist_ok=True)
    for old in list((a.out / "images").glob("*")) + list((a.out / "truth/masks").glob("*")):
        old.unlink()

    # Camera shake: about a third of the photos are clearly blurred (dim light, handheld), like the real set.
    shaky = rng.random(a.n) < a.shaky
    shake = np.where(shaky, rng.uniform(16, 32, a.n), rng.uniform(0, 5, a.n)) * size[0] / FULL_SIZE[0]

    print(f"rendering {a.n} photos at {size[0]}x{size[1]} (supersampling {a.ss}x{a.ss})")
    t0 = time.time()
    dirs = camera_dirs(K, DIST_TRUE, size, a.ss)
    for i, (name, (R, t)) in enumerate(zip(names, poses)):
        img, mask = render(scene, dirs, R, t, size, a.ss, rng, shake_px=shake[i])
        cv2.imwrite(str(a.out / "images" / name), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        cv2.imwrite(str(a.out / "truth/masks" / f"{Path(name).stem}.png"), mask.astype(np.uint8) * 255)
        note = f", held rotated {rolled[i]:+.0f} deg" if i in rolled else ""
        print(f"  {name}  {time.time() - t0:6.1f} s  (shake {shake[i]:.1f} px{note})", flush=True)

    frames = [{"file": f"images/{n}", "R": R, "t": t, "shake_px": round(float(s), 2)}
              for n, (R, t), s in zip(names, poses, shake)]
    save_cameras(a.out / "truth/cameras.json", K, DIST_TRUE, size[0], size[1], frames)
    shape.to_json(a.out / "truth/shape.json")
    calib = {"K": K_OURS.tolist(), "dist": DIST_OURS.tolist(), "W": FULL_SIZE[0], "H": FULL_SIZE[1],
             "note": "synthetic: deliberately imperfect calibration (true values in truth/cameras.json)"}
    (a.out / "calib.json").write_text(json.dumps(calib, indent=2))

    model, sim = fake_colmap(shape, scene, names, poses, K, DIST_TRUE, size, rng)
    write_model_txt(a.out / "colmap/sparse_txt", model)
    (a.out / "truth/colmap_similarity.json").write_text(json.dumps(
        {"note": "X_colmap = s * R @ X_world + t", "s": sim.s, "R": sim.R.tolist(), "t": sim.t.tolist()}, indent=2))
    print(f"COLMAP-style model: {len(model.images)} images, {len(model.points.ids)} points, "
          f"scale {sim.s:.5f} COLMAP units per mm")

    if not a.no_poses:
        print("\nour poses (pgm.estimate_poses, --thresh-px 5 --max-rms 3, as for data/bread):")
        estimate_poses.main([str(a.out), "--calib", str(a.out / "calib.json"), "--mat", str(a.mat),
                             "--thresh-px", "5", "--max-rms", "3"])
    print(f"\ndone: {a.out} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
