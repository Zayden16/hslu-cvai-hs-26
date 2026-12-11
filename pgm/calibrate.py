"""Calibrate the camera from photos of the ChArUco board (own Zhang implementation).

    python -m pgm.calibrate calib_photos/ --board targets/charuco_board.json --square-mm 25.30 --out calib.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .camera import project, rodrigues
from .targets import CharucoSpec, detect_charuco
from .zhang import calibrate

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def list_images(folder: Path) -> list[Path]:
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if not files:
        raise SystemExit(f"no images in {folder}")
    return files


def coverage(points: list[np.ndarray], W: int, H: int, cells: int = 10) -> float:
    """Fraction of a cells x cells grid over the image that contains at least one detected corner."""
    hit = np.zeros((cells, cells), bool)
    for uv in points:
        ix = np.clip((uv[:, 0] / W * cells).astype(int), 0, cells - 1)
        iy = np.clip((uv[:, 1] / H * cells).astype(int), 0, cells - 1)
        hit[iy, ix] = True
    return float(hit.mean())


def draw_debug(img: np.ndarray, detected: np.ndarray, reprojected: np.ndarray, text: str) -> np.ndarray:
    out = img.copy()
    r = max(3, round(img.shape[1] / 400))
    for p in detected:
        cv2.circle(out, tuple(np.round(p).astype(int)), r, (0, 255, 0), max(1, r // 3))
    for p in reprojected:
        cv2.drawMarker(out, tuple(np.round(p).astype(int)), (0, 0, 255), cv2.MARKER_CROSS, 2 * r, max(1, r // 3))
    cv2.putText(out, text, (20, 20 + 10 * r), cv2.FONT_HERSHEY_SIMPLEX, r / 3, (0, 0, 255), max(1, r // 2))
    scale = min(1.0, 1600 / out.shape[1])
    return cv2.resize(out, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", type=Path, help="folder with calibration photos")
    ap.add_argument("--board", type=Path, default=Path("targets/charuco_board.json"))
    ap.add_argument("--square-mm", type=float, help="measured square size of the print (default: designed size)")
    ap.add_argument("--out", type=Path, default=Path("calib.json"))
    ap.add_argument("--k3", action="store_true", help="also estimate k3 (only for strong distortion / wide angle)")
    ap.add_argument("--no-tangential", action="store_true", help="fix p1 = p2 = 0")
    ap.add_argument("--min-corners", type=int, default=12)
    ap.add_argument("--max-view-rms", type=float, default=1.0,
                    help="drop views above this reprojection RMS (px) and recalibrate")
    ap.add_argument("--debug-dir", type=Path, help="write annotated images (green = detected, red = reprojected)")
    ap.add_argument("--compare-opencv", action="store_true", help="also run cv2.calibrateCamera for reference")
    a = ap.parse_args(argv)

    spec = CharucoSpec.load(a.board)
    square_mm = a.square_mm or spec.square_mm
    files = list_images(a.images)

    size = None
    views = []  # (file, obj, uv)
    for f in files:
        gray = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            print(f"  {f.name}: unreadable, skipped")
            continue
        if size is None:
            size = (gray.shape[1], gray.shape[0])
        elif (gray.shape[1], gray.shape[0]) != size:
            raise SystemExit(f"{f.name} is {gray.shape[1]}x{gray.shape[0]}, expected {size[0]}x{size[1]}: "
                             "all calibration photos must have the same size and orientation")
        obj, uv, _ = detect_charuco(gray, spec, square_mm)
        if len(obj) < a.min_corners:
            print(f"  {f.name}: {len(obj)} corners, skipped")
            continue
        s = np.linalg.svd(obj[:, :2] - obj[:, :2].mean(axis=0), compute_uv=False)
        if s[1] < 0.1 * s[0]:
            print(f"  {f.name}: corners nearly collinear, skipped")
            continue
        views.append((f, obj, uv))
    if len(views) < 3:
        raise SystemExit(f"need at least 3 usable views, got {len(views)}")
    W, H = size
    print(f"{len(views)}/{len(files)} usable views, image {W}x{H}, "
          f"corner coverage {100 * coverage([v[2] for v in views], W, H):.0f}% of the image")

    def run(vs):
        return calibrate([v[1] for v in vs], [v[2] for v in vs], (W, H),
                         estimate_k3=a.k3, estimate_tangential=not a.no_tangential)

    res = run(views)
    bad = [i for i, e in enumerate(res.per_view_rms) if e > a.max_view_rms]
    if bad and len(views) - len(bad) >= 3:
        for i in bad:
            print(f"  {views[i][0].name}: RMS {res.per_view_rms[i]:.2f} px > {a.max_view_rms}, dropped")
        views = [v for i, v in enumerate(views) if i not in set(bad)]
        res = run(views)

    K, dist = res.K, res.dist
    np.set_printoptions(precision=4, suppress=True)
    print(f"\nreprojection RMS {res.rms:.3f} px over {len(views)} views")
    print("K =\n", K)
    print("dist [k1 k2 p1 p2 k3] =", dist)
    print("1-sigma:", ", ".join(f"{k} {v:.3g}" for k, v in res.std.items()))
    worst = np.argsort(res.per_view_rms)[::-1][:5]
    print("worst views:", ", ".join(f"{views[i][0].name} {res.per_view_rms[i]:.2f}px" for i in worst))

    out = {
        "K": K.tolist(), "dist": dist.tolist(), "W": W, "H": H,
        "rms_px": res.rms, "std": res.std,
        "board": str(a.board), "square_mm": square_mm,
        "views": [{"file": v[0].name, "n": len(v[1]), "rms_px": e} for v, e in zip(views, res.per_view_rms)],
    }

    if a.compare_opencv:
        flags = (0 if a.k3 else cv2.CALIB_FIX_K3) | (cv2.CALIB_ZERO_TANGENT_DIST if a.no_tangential else 0)
        rms_cv, K_cv, d_cv, _, _ = cv2.calibrateCamera(
            [v[1].astype(np.float32) for v in views], [v[2].astype(np.float32) for v in views],
            (W, H), None, None, flags=flags)
        d_cv = np.asarray(d_cv).ravel()[:5]
        print(f"\nOpenCV reference: RMS {rms_cv:.3f} px")
        print("K_cv =\n", K_cv)
        print("dist_cv =", d_cv)
        print(f"fx diff {K[0, 0] - K_cv[0, 0]:+.2f} px, fy {K[1, 1] - K_cv[1, 1]:+.2f}, "
              f"cx {K[0, 2] - K_cv[0, 2]:+.2f}, cy {K[1, 2] - K_cv[1, 2]:+.2f}")
        out["opencv"] = {"K": K_cv.tolist(), "dist": d_cv.tolist(), "rms_px": rms_cv}

    if a.debug_dir:
        a.debug_dir.mkdir(parents=True, exist_ok=True)
        for (f, obj, uv), rv, tv, e in zip(views, res.rvecs, res.tvecs, res.per_view_rms):
            reproj = project(obj, rodrigues(rv), tv, K, dist)
            img = cv2.imread(str(f))
            cv2.imwrite(str(a.debug_dir / f"{f.stem}_calib.jpg"), draw_debug(img, uv, reproj, f"RMS {e:.2f}px"))

    a.out.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
