"""Object masks with GrabCut, seeded from the camera poses.

    python -m pgm.masks data/bread --cameras data/bread/cameras_colmap.json --debug-dir debug/masks

Writes <dataset>/masks/<stem>.png (255 = object, 0 = background) for every photo that has a pose.

Instead of guessing a start rectangle, the seeds come from the scene geometry (world frame in mm):
- outside the projected carving box (--box)          -> definitely background
- white pixels on the projected screen                -> definitely background
- black pixels inside the projected marker squares    -> definitely background (the object may
                                                         cover a marker, but it is not black)
- other unsaturated pixels on the screen (shadow, glare) -> probably background
- the projection of a small cylinder at the origin    -> definitely object (--core), because the
  object sits there (a projection of anything inside the object is covered by the object)
- everything else inside the box                      -> probably object
GrabCut (OpenCV) then sorts the "probably" pixels by colour. Afterwards: keep the region that
touches the core, fill holes, smooth, and scale back to full resolution.

The box is generous, so dark background right behind the object (the tyre) can end up in a mask.
A second pass fixes that: carve a first hull from these masks (the other views carve away what
one bad mask let through), then run again with --hull points.ply. The object must then lie inside
the hull's silhouette plus a small margin:

    python -m pgm.masks data/bread --cameras ...               # pass 1
    python -m pgm.carve data/bread --cameras ...               # first hull
    python -m pgm.masks data/bread --cameras ... --hull data/bread/points.ply   # pass 2
    python -m pgm.carve data/bread --cameras ...               # final hull
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from .camera import load_cameras, project
from .carve import silhouette
from .estimate_poses import scale_intrinsics
from .ply import read_ply
from .targets import MarkerMat


def box_points(box, n: int = 12) -> np.ndarray:
    """Points along the 12 edges of an axis-aligned box (straight edges curve under distortion)."""
    x0, x1, y0, y1, z0, z1 = box
    s = np.linspace(0, 1, n)
    P = []
    for y in (y0, y1):
        for z in (z0, z1):
            P.append(np.column_stack([x0 + (x1 - x0) * s, np.full(n, y), np.full(n, z)]))
    for x in (x0, x1):
        for z in (z0, z1):
            P.append(np.column_stack([np.full(n, x), y0 + (y1 - y0) * s, np.full(n, z)]))
    for x in (x0, x1):
        for y in (y0, y1):
            P.append(np.column_stack([np.full(n, x), np.full(n, y), z0 + (z1 - z0) * s]))
    return np.vstack(P)


def cylinder_points(radius: float, z0: float, z1: float, n: int = 24) -> np.ndarray:
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.column_stack([radius * np.cos(a), radius * np.sin(a)])
    return np.vstack([np.column_stack([ring, np.full(n, z)]) for z in (z0, z1)])


def hull_mask(uv: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Filled convex hull of projected points, as a boolean image."""
    m = np.zeros(shape, np.uint8)
    hull = cv2.convexHull(np.round(uv).astype(np.int32))
    cv2.fillConvexPoly(m, hull, 1)
    return m.astype(bool)


def grabcut_mask(img: np.ndarray, K: np.ndarray, dist: np.ndarray, R: np.ndarray, t: np.ndarray,
                 box, core, mat: MarkerMat, iters: int = 5, region: np.ndarray | None = None):
    """Object mask (bool) for one image at its given resolution, plus the seed regions for debugging.

    region (optional, bool image) further limits where the object can be, e.g. a hull's silhouette.
    """
    shape = img.shape[:2]
    in_box = hull_mask(project(box_points(box), R, t, K, dist), shape)
    if region is not None:
        in_box &= region
    core_m = hull_mask(project(cylinder_points(*core), R, t, K, dist), shape) if core[0] > 0 else np.zeros(shape, bool)
    w, h = np.array(mat.paper_mm) / 2
    screen = hull_mask(project(np.array([[-w, -h, 0], [w, -h, 0], [w, h, 0], [-w, h, 0]], float), R, t, K, dist),
                       shape)
    markers = np.zeros(shape, bool)
    for c in mat.corners_world().values():
        markers |= hull_mask(project(c, R, t, K, dist), shape)

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    sat, val = hsv[..., 1], hsv[..., 2]
    grey = screen & (sat < 50)  # screen, glare and shadows on it: rarely the object
    white = grey & (val > 170)
    black = markers & (val < 80) & (sat < 90)  # marker cells; the object can cover them, but is not black

    m = np.full(shape, cv2.GC_BGD, np.uint8)
    m[in_box] = cv2.GC_PR_FGD
    m[in_box & grey] = cv2.GC_PR_BGD
    m[white | black] = cv2.GC_BGD
    m[core_m & in_box] = cv2.GC_FGD
    if not (m == cv2.GC_BGD).any() or not np.isin(m, (cv2.GC_FGD, cv2.GC_PR_FGD)).any():
        return None, (in_box, core_m)
    bgd, fgd = np.zeros((1, 65)), np.zeros((1, 65))
    cv2.grabCut(img, m, None, bgd, fgd, iters, cv2.GC_INIT_WITH_MASK)
    fg = np.isin(m, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
    return clean(fg, core_m), (in_box, core_m)


def clean(fg: np.ndarray, core: np.ndarray) -> np.ndarray:
    """Smooth, keep the component(s) touching the core (else the largest), fill holes."""
    k = max(3, round(min(fg.shape) / 250) | 1)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    if n <= 1:
        return np.zeros(fg.shape, bool)
    ids = np.unique(lab[core & (lab > 0)]) if core.any() else []
    if len(ids) == 0:
        ids = [1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))]
    keep = np.isin(lab, ids).astype(np.uint8)
    # Fill holes: background that cannot be reached from the image border.
    inv = (1 - keep).astype(np.uint8)
    ff = np.zeros((inv.shape[0] + 2, inv.shape[1] + 2), np.uint8)
    border = np.zeros_like(inv)
    border[0, :] = border[-1, :] = border[:, 0] = border[:, -1] = 1
    for y, x in zip(*np.nonzero(border & inv)):
        if ff[y + 1, x + 1] == 0:
            cv2.floodFill(inv, ff, (int(x), int(y)), 2)
    return (keep == 1) | (inv == 1)


def overlay(img: np.ndarray, mask: np.ndarray, seeds) -> np.ndarray:
    in_box, core = seeds
    out = img.copy()
    out[mask] = (0.55 * out[mask] + 0.45 * np.array([60, 200, 60])).astype(np.uint8)
    for region, col in ((mask, (0, 0, 255)), (in_box, (0, 220, 255)), (core, (255, 120, 0))):
        cs, _ = cv2.findContours(region.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, cs, -1, col, 2)
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--cameras", type=Path, help="poses to seed from (default: <dataset>/cameras.json)")
    ap.add_argument("--box", type=float, nargs=6, default=[-70, 70, -70, 70, 0, 90],
                    metavar=("X0", "X1", "Y0", "Y1", "Z0", "Z1"), help="region that contains the object (mm)")
    ap.add_argument("--core", type=float, nargs=3, default=[15, 5, 30], metavar=("R", "Z0", "Z1"),
                    help="cylinder at the origin that is surely inside the object (mm); R = 0 disables")
    ap.add_argument("--mat", type=Path, default=Path("targets/marker_mat_ipad.json"), help="for the screen size")
    ap.add_argument("--work-px", type=int, default=1000, help="long image side for GrabCut")
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--hull", type=Path,
                    help="points.ply of a first visual hull: the object must lie in its silhouette (+ margin)")
    ap.add_argument("--hull-margin", type=float, default=0.02, help="margin around the hull, fraction of the long side")
    ap.add_argument("--hull-voxel", type=float, default=1.0, help="voxel size the hull was carved with (mm)")
    ap.add_argument("--out-dir", type=Path, help="default: <dataset>/masks")
    ap.add_argument("--debug-dir", type=Path, help="write overlays (green = mask, yellow = box, blue = core)")
    a = ap.parse_args(argv)

    cams = load_cameras(a.cameras or a.dataset / "cameras.json")
    mat = MarkerMat.load(a.mat)
    out_dir = a.out_dir or a.dataset / "masks"
    out_dir.mkdir(parents=True, exist_ok=True)
    if a.debug_dir:
        a.debug_dir.mkdir(parents=True, exist_ok=True)
    s = min(1.0, a.work_px / max(cams["W"], cams["H"]))
    work = (round(cams["W"] * s), round(cams["H"] * s))
    K = scale_intrinsics(cams["K"], (cams["W"], cams["H"]), work)
    hull_pts = read_ply(a.hull)[0] if a.hull else None
    if hull_pts is not None:
        margin = max(1, round(a.hull_margin * max(work)))
        grow = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin + 1, 2 * margin + 1))
        print(f"limiting the object to the silhouette of {a.hull} ({len(hull_pts)} points) + {margin} px")

    areas = []
    for f in cams["frames"]:
        path = a.dataset / f["file"]
        full = cv2.imread(str(path))
        if full is None:
            print(f"  {path.name}: unreadable, skipped")
            continue
        img = cv2.resize(full, work, interpolation=cv2.INTER_AREA)
        region = None
        if hull_pts is not None:
            sil = silhouette(hull_pts, f["R"], f["t"], K, cams["dist"], work, a.hull_voxel)
            region = cv2.dilate(sil.astype(np.uint8), grow) > 0
        mask, seeds = grabcut_mask(img, K, cams["dist"], f["R"], f["t"], a.box, a.core, mat, a.iters, region)
        if mask is None:
            print(f"  {path.name}: object region not in view, skipped")
            continue
        big = cv2.resize(mask.astype(np.float32), (full.shape[1], full.shape[0]), interpolation=cv2.INTER_LINEAR)
        cv2.imwrite(str(out_dir / f"{path.stem}.png"), (big >= 0.5).astype(np.uint8) * 255)
        areas.append(mask.mean())
        print(f"  {path.name:<20} object {mask.mean() * 100:5.1f} % of the image", flush=True)
        if a.debug_dir:
            cv2.imwrite(str(a.debug_dir / f"{path.stem}.jpg"), overlay(img, mask, seeds))
    if areas:
        print(f"wrote {len(areas)} masks to {out_dir}")
    else:
        raise SystemExit("no masks written")


if __name__ == "__main__":
    main()
