"""Draw camera frustums of one or more cameras.json files, to sanity-check poses.

    python -m pgm.show_cameras data/bread/cameras.json data/bread/cameras_colmap.json --links \
        --points data/bread/points.ply --out debug/cameras.png

Each pose set gets its own colour. A frustum is the camera centre plus the image rectangle at
--size mm in front of it; the thick edge is the top row of the photo, so rotated photos stand out.
--links connects the same photo in the first two sets (shows pose differences).
Also drawn: world axes (X red, Y green, Z blue, 50 mm), the carving box and the marker mat.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .camera import camera_center, load_cameras
from .ply import read_ply
from .targets import MarkerMat

COLOURS = ["#1f6fd1", "#d1421f", "#2a9d3a", "#8a3ffc", "#b8860b"]


def frustum_lines(K: np.ndarray, W: int, H: int, R: np.ndarray, t: np.ndarray, size: float):
    """Line segments (list of (2,3) arrays) of one camera frustum, plus its top edge separately."""
    C = camera_center(R, t)
    px = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], float)
    xn = np.column_stack([(px[:, 0] - K[0, 2]) / K[0, 0], (px[:, 1] - K[1, 2]) / K[1, 1], np.ones(4)])
    corners = C + (xn * size) @ R  # R^T x_cam for each row
    segs = [np.stack([C, c]) for c in corners]
    segs += [np.stack([corners[i], corners[(i + 1) % 4]]) for i in (1, 2, 3)]
    return segs, np.stack([corners[0], corners[1]])


def box_lines(b) -> list[np.ndarray]:
    x0, x1, y0, y1, z0, z1 = b
    P = np.array([[x, y, z] for z in (z0, z1) for y in (y0, y1) for x in (x0, x1)], float)
    edges = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]
    return [P[[i, j]] for i, j in edges]


def draw(ax, sets, labels, a, pts, mat):
    from matplotlib.lines import Line2D

    for k, (cams, label) in enumerate(zip(sets, labels)):
        col = COLOURS[k % len(COLOURS)]
        for f in cams["frames"]:
            segs, top = frustum_lines(cams["K"], cams["W"], cams["H"], f["R"], f["t"], a.size)
            for s in segs:
                ax.plot(*s.T, color=col, lw=0.6, alpha=0.8)
            ax.plot(*top.T, color=col, lw=2.0)
        C = np.array([camera_center(f["R"], f["t"]) for f in cams["frames"]])
        ax.scatter(*C.T, color=col, s=6)
    if a.links and len(sets) >= 2:
        other = {f["file"]: f for f in sets[1]["frames"]}
        for f in sets[0]["frames"]:
            if f["file"] in other:
                g = other[f["file"]]
                ax.plot(*np.stack([camera_center(f["R"], f["t"]), camera_center(g["R"], g["t"])]).T,
                        color="black", lw=1.0)
    for s in box_lines(a.box):
        ax.plot(*s.T, color="grey", lw=0.8, ls="--")
    for axis, col in zip(np.eye(3) * 50, ("red", "green", "blue")):
        ax.plot(*np.stack([np.zeros(3), axis]).T, color=col, lw=2)
    if mat is not None:
        w, h = np.array(mat.paper_mm) / 2
        ax.plot([-w, w, w, -w, -w], [-h, -h, h, h, -h], [0, 0, 0, 0, 0], color="black", lw=0.8)
        for c in mat.corners_world().values():
            ax.plot(*np.vstack([c, c[:1]]).T, color="black", lw=0.6)
    if pts is not None:
        xyz, rgb = pts
        ax.scatter(*xyz.T, c=rgb / 255.0, s=0.5, depthshade=False)
    handles = [Line2D([], [], color=COLOURS[k % len(COLOURS)], label=f"{lab} ({len(s['frames'])})")
               for k, (s, lab) in enumerate(zip(sets, labels))]
    return handles


def set_equal(ax, P: np.ndarray) -> None:
    lo, hi = P.min(0), P.max(0)
    c, r = (lo + hi) / 2, (hi - lo).max() / 2 * 1.05
    ax.set_xlim(c[0] - r, c[0] + r)
    ax.set_ylim(c[1] - r, c[1] + r)
    ax.set_zlim(c[2] - r, c[2] + r)
    ax.set_box_aspect((1, 1, 1))
    ax.set_xlabel("X mm")
    ax.set_ylabel("Y mm")
    ax.set_zlabel("Z mm")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cameras", type=Path, nargs="+", help="one or more cameras.json")
    ap.add_argument("--labels", nargs="+", help="legend names (default: file names)")
    ap.add_argument("--points", type=Path, help="points.ply to draw as well")
    ap.add_argument("--max-points", type=int, default=20000)
    ap.add_argument("--box", type=float, nargs=6, default=[-70, 70, -70, 70, 0, 90],
                    metavar=("X0", "X1", "Y0", "Y1", "Z0", "Z1"), help="carving box in mm")
    ap.add_argument("--mat", type=Path, default=Path("targets/marker_mat_ipad.json"),
                    help="marker mat to draw ('' = none)")
    ap.add_argument("--size", type=float, default=40.0, help="frustum depth in world units")
    ap.add_argument("--links", action="store_true", help="connect the same photo in the first two sets")
    ap.add_argument("--out", type=Path, help="save the figure here (PNG)")
    ap.add_argument("--show", action="store_true", help="open an interactive window")
    a = ap.parse_args(argv)

    import matplotlib
    if not a.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sets = [load_cameras(p) for p in a.cameras]
    labels = a.labels or [p.stem for p in a.cameras]
    pts = None
    if a.points:
        xyz, rgb = read_ply(a.points)
        if len(xyz) > a.max_points:
            idx = np.random.default_rng(0).choice(len(xyz), a.max_points, replace=False)
            xyz, rgb = xyz[idx], rgb[idx]
        pts = (xyz, rgb)
    mat = MarkerMat.load(a.mat) if a.mat and str(a.mat) and a.mat.exists() else None

    allC = np.vstack([[camera_center(f["R"], f["t"]) for f in s["frames"]] for s in sets]
                     + [np.array([[a.box[0], a.box[2], a.box[4]], [a.box[1], a.box[3], a.box[5]]])])
    fig = plt.figure(figsize=(15, 7.5))
    for k, (elev, azim, title) in enumerate([(25, -60, "oblique"), (90, -90, "top view")]):
        ax = fig.add_subplot(1, 2, k + 1, projection="3d")
        handles = draw(ax, sets, labels, a, pts, mat)
        set_equal(ax, allC)
        ax.view_init(elev=elev, azim=azim)
        ax.set_title(title)
        if elev == 90:  # top view: the Z axis points at the viewer
            ax.set_zticks([])
            ax.set_zlabel("")
    fig.legend(handles=handles, loc="upper center", ncol=len(handles))
    fig.tight_layout()
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(a.out, dpi=130)
        print(f"wrote {a.out}")
    if a.show:
        plt.show()


if __name__ == "__main__":
    main()
