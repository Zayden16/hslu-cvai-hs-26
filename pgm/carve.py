"""Visual hull by space carving -> points.ply (xyz + rgb), the start point for Gaussian splatting.

    python -m pgm.carve data/bread --cameras data/bread/cameras_colmap.json --debug-dir debug/carve

1. A grid of voxels (cubes of --voxel mm) fills the box (--box) that surely contains the object.
2. For every photo with a mask, all voxel centres are projected into the photo (lens distortion
   included). A voxel that lands on background gets a "miss"; landing outside the photo doesn't count.
3. Voxels with more than --max-miss misses are carved away. Allowing a few misses tolerates a single
   bad mask or a slightly wrong pose; 0 is the textbook visual hull.
4. Surface voxels (at least one carved neighbour) are coloured from the photos that face them and
   written to points.ply in mm.

Checks printed at the end: size and volume of the hull, and how well its silhouette matches each
mask (IoU). A photo with a low IoU has a bad mask or a bad pose. With --truth (synthetic data)
the hull is also compared to the true shape.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from .camera import camera_center, distort, load_cameras, pixels_to_normalized
from .estimate_poses import scale_intrinsics
from .metrics import iou
from .ply import write_ply


def grid_axes(box, voxel: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x0, x1, y0, y1, z0, z1 = box
    return (np.arange(x0 + voxel / 2, x1, voxel), np.arange(y0 + voxel / 2, y1, voxel),
            np.arange(z0 + voxel / 2, z1, voxel))


def grid_points(axes) -> np.ndarray:
    X, Y, Z = np.meshgrid(*axes, indexing="ij")
    return np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])


def project_checked(X: np.ndarray, R: np.ndarray, t: np.ndarray, K: np.ndarray, dist: np.ndarray,
                    size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Pixels (N,2) and a validity flag: in front of the camera and inside the image.

    Points far outside the field of view are rejected before distortion, because the distortion
    polynomial can fold them back into the image (e.g. k2 < 0).
    """
    W, H = size
    Xc = X @ R.T + t
    z = Xc[:, 2]
    ok = z > 1e-6
    xn = Xc[:, :2] / np.where(ok, z, 1.0)[:, None]
    corners = np.array([[0, 0], [W - 1, 0], [0, H - 1], [W - 1, H - 1]], float)
    r2_max = 1.1 * (pixels_to_normalized(corners, K, dist) ** 2).sum(1).max()
    ok &= (xn ** 2).sum(1) <= r2_max
    uv = distort(xn, dist) @ K[:2, :2].T + K[:2, 2]
    ok &= (uv[:, 0] > -0.5) & (uv[:, 0] < W - 0.5) & (uv[:, 1] > -0.5) & (uv[:, 1] < H - 0.5)
    return uv, ok


def load_views(cams: dict, dataset: Path, mask_dir: Path, long_px: int, with_images: bool = True):
    """Per frame with a mask: (frame, K at mask resolution, mask bool, image RGB or None)."""
    s = min(1.0, long_px / max(cams["W"], cams["H"]))
    size = (round(cams["W"] * s), round(cams["H"] * s))
    K = scale_intrinsics(cams["K"], (cams["W"], cams["H"]), size)
    views, missing = [], []
    for f in cams["frames"]:
        stem = Path(f["file"]).stem
        m = cv2.imread(str(mask_dir / f"{stem}.png"), cv2.IMREAD_GRAYSCALE)
        if m is None:
            missing.append(stem)
            continue
        m = cv2.resize(m, size, interpolation=cv2.INTER_AREA) > 127
        img = None
        if with_images:
            bgr = cv2.imread(str(dataset / f["file"]))
            img = cv2.resize(bgr, size, interpolation=cv2.INTER_AREA)[:, :, ::-1] if bgr is not None else None
        views.append((f, K, m, img))
    return views, size, missing


def carve(P: np.ndarray, views, size, dist: np.ndarray, max_miss: int) -> tuple[np.ndarray, np.ndarray]:
    """Occupancy (N,) bool and number of photos that saw each voxel (N,)."""
    miss = np.zeros(len(P), np.int32)
    seen = np.zeros(len(P), np.int32)
    alive = np.arange(len(P))
    for f, K, m, _ in views:
        uv, ok = project_checked(P[alive], f["R"], f["t"], K, dist, size)
        u = np.clip(np.round(uv[:, 0]).astype(int), 0, size[0] - 1)
        v = np.clip(np.round(uv[:, 1]).astype(int), 0, size[1] - 1)
        inside = ok & m[v, u]
        seen[alive[ok]] += 1
        miss[alive[ok & ~inside]] += 1
        alive = alive[miss[alive] <= max_miss]
    occ = np.zeros(len(P), bool)
    occ[alive] = True
    return occ, seen


def surface_and_normals(occ: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Surface voxels (some 6-neighbour empty; below the grid counts as solid ground) and outward normals."""
    pad = np.pad(occ, 1, constant_values=False)
    pad[:, :, 0] = pad[:, :, 1]  # the object stands on the box floor: not a visible surface
    inner = pad[1:-1, 1:-1, 1:-1]
    full = (pad[2:, 1:-1, 1:-1] & pad[:-2, 1:-1, 1:-1] & pad[1:-1, 2:, 1:-1] & pad[1:-1, :-2, 1:-1]
            & pad[1:-1, 1:-1, 2:] & pad[1:-1, 1:-1, :-2])
    surf = inner & ~full
    # Smooth the occupancy a little (3x3x3 box filter twice), the normal is minus its gradient.
    o = occ.astype(np.float32)
    for _ in range(2):
        p = np.pad(o, 1, mode="edge")
        o = sum(p[i:i + o.shape[0], j:j + o.shape[1], k:k + o.shape[2]]
                for i in range(3) for j in range(3) for k in range(3)) / 27.0
    g = np.stack(np.gradient(o), axis=-1)[surf]
    n = -g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)
    return surf, n


def colour(Ps: np.ndarray, normals: np.ndarray, views, size, dist: np.ndarray, power: float = 4.0) -> np.ndarray:
    """RGB per surface point: average over photos, weighted by how frontally they see the point."""
    acc = np.zeros((len(Ps), 3))
    wsum = np.zeros(len(Ps))
    for f, K, m, img in views:
        if img is None:
            continue
        uv, ok = project_checked(Ps, f["R"], f["t"], K, dist, size)
        view = camera_center(f["R"], f["t"]) - Ps
        view /= np.linalg.norm(view, axis=1, keepdims=True)
        w = np.clip((normals * view).sum(1), 0, None) ** power
        u = np.clip(np.round(uv[:, 0]).astype(int), 0, size[0] - 1)
        v = np.clip(np.round(uv[:, 1]).astype(int), 0, size[1] - 1)
        w = w * (ok & m[v, u])
        acc += w[:, None] * img[v, u]
        wsum += w
    rgb = acc / np.maximum(wsum, 1e-12)[:, None]
    if (wsum > 0).any():
        rgb[wsum == 0] = np.median(rgb[wsum > 0], axis=0)
    return np.clip(rgb + 0.5, 0, 255).astype(np.uint8)


def silhouette(P: np.ndarray, R: np.ndarray, t: np.ndarray, K: np.ndarray, dist: np.ndarray,
               size: tuple[int, int], voxel: float) -> np.ndarray:
    """Silhouette (bool image) of a voxel set or its surface points: splat the centres, then close the gaps."""
    uv, ok = project_checked(P, R, t, K, dist, size)
    sil = np.zeros((size[1], size[0]), np.uint8)
    uvi = np.round(uv[ok]).astype(int)
    sil[uvi[:, 1], uvi[:, 0]] = 1
    depth = np.linalg.norm(camera_center(R, t) - P.mean(0)) if len(P) else 1.0
    r = max(1, int(np.ceil(voxel * K[0, 0] / depth / 2)))
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    sil = cv2.morphologyEx(cv2.dilate(sil, ker), cv2.MORPH_CLOSE, ker)
    # Fill the inside (surface points of the far side may leave holes).
    cs, _ = cv2.findContours(sil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(sil, cs, -1, 1, cv2.FILLED)
    return sil > 0


def silhouette_iou(P_occ: np.ndarray, views, size, dist: np.ndarray, voxel: float) -> list[tuple[str, float]]:
    """IoU between each mask and the hull's silhouette."""
    return [(Path(f["file"]).name, iou(silhouette(P_occ, f["R"], f["t"], K, dist, size, voxel), m))
            for f, K, m, _ in views]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--cameras", type=Path, help="default: <dataset>/cameras.json")
    ap.add_argument("--masks", type=Path, help="default: <dataset>/masks")
    ap.add_argument("--box", type=float, nargs=6, default=[-70, 70, -70, 70, 0, 90],
                    metavar=("X0", "X1", "Y0", "Y1", "Z0", "Z1"), help="carving box in mm")
    ap.add_argument("--voxel", type=float, default=1.0, help="voxel size in mm")
    ap.add_argument("--max-miss", type=int, default=2, help="photos a voxel may fall outside the mask in")
    ap.add_argument("--min-seen", type=int, default=3, help="drop voxels seen by fewer photos")
    ap.add_argument("--mask-px", type=int, default=1000, help="long side of masks/images used for carving")
    ap.add_argument("--out", type=Path, help="default: <dataset>/points.ply")
    ap.add_argument("--truth", type=Path, help="synthetic data: truth/shape.json to compare with")
    a = ap.parse_args(argv)

    cams = load_cameras(a.cameras or a.dataset / "cameras.json")
    views, size, missing = load_views(cams, a.dataset, a.masks or a.dataset / "masks", a.mask_px)
    if missing:
        print(f"no mask for {len(missing)} photos (skipped): {', '.join(missing[:8])}{' ...' if len(missing) > 8 else ''}")
    if len(views) < 3:
        raise SystemExit("need masks for at least 3 posed photos")
    axes = grid_axes(a.box, a.voxel)
    shape = tuple(len(x) for x in axes)
    P = grid_points(axes)
    print(f"carving {shape[0]}x{shape[1]}x{shape[2]} = {len(P):,} voxels of {a.voxel} mm with {len(views)} photos "
          f"at {size[0]}x{size[1]}, max {a.max_miss} misses")

    occ, seen = carve(P, views, size, cams["dist"], a.max_miss)
    occ &= seen >= a.min_seen
    if not occ.any():
        raise SystemExit("everything was carved away: check masks, poses and the box")
    grid = occ.reshape(shape)
    surf, normals = surface_and_normals(grid)
    Ps = grid_points(axes).reshape(*shape, 3)[surf]
    rgb = colour(Ps, normals, views, size, cams["dist"])
    out = a.out or a.dataset / "points.ply"
    write_ply(out, Ps, rgb)

    Po = P[occ]
    lo, hi = Po.min(0) - a.voxel / 2, Po.max(0) + a.voxel / 2
    print(f"hull: {occ.sum():,} voxels = {occ.sum() * a.voxel ** 3 / 1000:.1f} cm^3, "
          f"size {hi[0] - lo[0]:.0f} x {hi[1] - lo[1]:.0f} x {hi[2] - lo[2]:.0f} mm "
          f"(X {lo[0]:.0f}..{hi[0]:.0f}, Y {lo[1]:.0f}..{hi[1]:.0f}, Z {lo[2]:.0f}..{hi[2]:.0f})")
    touch = [name for name, sl in (("-X", grid[0]), ("+X", grid[-1]), ("-Y", grid[:, 0]), ("+Y", grid[:, -1]),
                                   ("top", grid[:, :, -1])) if sl.any()]
    if touch:
        print(f"  WARNING: the hull touches the box at {', '.join(touch)}; the object may be cut off (enlarge --box)")
    print(f"wrote {out} ({len(Ps):,} surface points)")

    ious = silhouette_iou(Po, views, size, cams["dist"], a.voxel)
    vals = np.array([v for _, v in ious])
    print(f"silhouette vs. mask IoU: median {np.median(vals):.3f}, min {vals.min():.3f}")
    for name, v in sorted(ious, key=lambda x: x[1])[:5]:
        flag = "  <- check mask / pose" if v < 0.9 else ""
        print(f"    {name:<20} {v:.3f}{flag}")

    if a.truth:
        from .make_synthetic import BreadShape

        true = BreadShape.from_json(a.truth).inside(P)
        inter = (occ & true).sum()
        print(f"vs. true shape: IoU {inter / (occ | true).sum():.3f}, keeps {inter / true.sum() * 100:.1f} % of the "
              f"object, hull is {(occ.sum() / true.sum() - 1) * 100:+.1f} % larger by volume")


if __name__ == "__main__":
    main()
