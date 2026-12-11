"""Camera poses from the ArUco turntable mat (own PnP) -> cameras.json.

    python -m pgm.estimate_poses dataset/ --calib calib.json --mat targets/marker_mat.json --marker-mm 40.1

Reads dataset/images/*, writes dataset/cameras.json (world frame = mat frame, mm, Z up).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .calibrate import list_images
from .camera import camera_center, project, rotation_angle_deg, save_cameras
from .pnp import solve_pnp
from .targets import MarkerMat, detect_markers


def scale_intrinsics(K: np.ndarray, calib_size: tuple[int, int], size: tuple[int, int]) -> np.ndarray:
    """Adapt K to a uniformly resized image (pixel-centre convention)."""
    s = size[0] / calib_size[0]
    if abs(size[1] / calib_size[1] - s) > 1e-3:
        raise SystemExit(f"images are {size[0]}x{size[1]} but calibration is {calib_size[0]}x{calib_size[1]} "
                         "with a different aspect ratio (rotated or cropped photos?)")
    K = K.copy()
    K[0, 0] *= s
    K[1, 1] *= s
    K[:2, 2] = (K[:2, 2] + 0.5) * s - 0.5
    return K


def draw_debug(img, detected: dict[int, np.ndarray], reproj: dict[int, np.ndarray], axes: np.ndarray, text: str):
    out = img.copy()
    r = max(3, round(img.shape[1] / 400))
    for c in detected.values():
        cv2.polylines(out, [np.round(c).astype(np.int32)], True, (0, 255, 0), max(1, r // 2))
    for c in reproj.values():
        for p in c:
            cv2.drawMarker(out, tuple(np.round(p).astype(int)), (0, 0, 255), cv2.MARKER_CROSS, 2 * r, max(1, r // 3))
    o = tuple(np.round(axes[0]).astype(int))
    for p, col in zip(axes[1:], [(0, 0, 255), (0, 255, 0), (255, 0, 0)]):  # X red, Y green, Z blue
        cv2.arrowedLine(out, o, tuple(np.round(p).astype(int)), col, max(2, r // 2))
    cv2.putText(out, text, (20, 20 + 10 * r), cv2.FONT_HERSHEY_SIMPLEX, r / 3, (0, 0, 255), max(1, r // 2))
    scale = min(1.0, 1600 / out.shape[1])
    return cv2.resize(out, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", type=Path, help="dataset folder containing images/")
    ap.add_argument("--calib", type=Path, default=Path("calib.json"))
    ap.add_argument("--mat", type=Path, default=Path("targets/marker_mat.json"))
    ap.add_argument("--marker-mm", type=float, help="measured marker side of the print (default: designed size)")
    ap.add_argument("--min-markers", type=int, default=2)
    ap.add_argument("--thresh-px", type=float, default=3.0, help="RANSAC inlier threshold")
    ap.add_argument("--max-rms", type=float, default=2.0, help="reject poses above this reprojection RMS (px)")
    ap.add_argument("--out", type=Path, help="default: <dataset>/cameras.json")
    ap.add_argument("--debug-dir", type=Path, help="write annotated images")
    ap.add_argument("--compare-opencv", action="store_true", help="also run cv2.solvePnP for reference")
    a = ap.parse_args(argv)

    calib = json.loads(a.calib.read_text())
    K0, dist = np.array(calib["K"], float), np.array(calib["dist"], float)
    mat = MarkerMat.load(a.mat)
    scale = (a.marker_mm / mat.marker_mm) if a.marker_mm else 1.0
    corners_w = mat.corners_world(scale)
    files = list_images(a.dataset / "images")

    K, size = None, None
    frames, failed, cv_diffs = [], [], []
    print(f"{'image':<24} {'mk':>2} {'rms px':>6} {'elev':>5} {'azim':>6} {'dist mm':>8}")
    for f in files:
        img = cv2.imread(str(f))
        if img is None:
            failed.append((f.name, "unreadable"))
            continue
        if size is None:
            size = (img.shape[1], img.shape[0])
            K = scale_intrinsics(K0, (calib["W"], calib["H"]), size)
        elif (img.shape[1], img.shape[0]) != size:
            failed.append((f.name, f"size {img.shape[1]}x{img.shape[0]} differs"))
            continue
        det = detect_markers(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), mat.dictionary, set(corners_w))
        if len(det) < a.min_markers:
            failed.append((f.name, f"{len(det)} markers"))
            continue
        ids = sorted(det)
        X = np.vstack([corners_w[i] for i in ids])
        uv = np.vstack([det[i] for i in ids])
        groups = np.repeat(ids, 4)
        try:
            res = solve_pnp(X, uv, K, dist, groups=groups, thresh_px=a.thresh_px)
        except RuntimeError as e:
            failed.append((f.name, str(e)))
            continue
        n_mk = len(np.unique(groups[res.inliers]))
        C = camera_center(res.R, res.t)
        if res.rms > a.max_rms or n_mk < a.min_markers or C[2] <= 0:
            failed.append((f.name, f"rms {res.rms:.2f}px, {n_mk} inlier markers, camera z {C[2]:.0f} mm"))
            continue
        elev = np.degrees(np.arctan2(C[2], np.hypot(C[0], C[1])))
        azim = np.degrees(np.arctan2(C[1], C[0]))
        print(f"{f.name:<24} {n_mk:>2} {res.rms:>6.2f} {elev:>5.1f} {azim:>6.1f} {np.linalg.norm(C):>8.1f}")
        frames.append({"file": f"images/{f.name}", "R": res.R, "t": res.t,
                       "rms_px": round(res.rms, 4), "markers": int(n_mk)})

        if a.compare_opencv:
            ok, rv, tv = cv2.solvePnP(X[res.inliers], uv[res.inliers], K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
            if ok:
                R_cv = cv2.Rodrigues(rv)[0]
                cv_diffs.append((rotation_angle_deg(res.R, R_cv),
                                 float(np.linalg.norm(C - camera_center(R_cv, tv.ravel())))))
        if a.debug_dir:
            a.debug_dir.mkdir(parents=True, exist_ok=True)
            reproj = {i: project(c, res.R, res.t, K, dist) for i, c in corners_w.items()}
            axes = project(np.array([[0, 0, 0], [50, 0, 0], [0, 50, 0], [0, 0, 50]], float), res.R, res.t, K, dist)
            cv2.imwrite(str(a.debug_dir / f"{f.stem}_pose.jpg"),
                        draw_debug(img, det, reproj, axes, f"{n_mk} markers, RMS {res.rms:.2f}px"))

    for name, why in failed:
        print(f"  {name}: no pose ({why})")
    if not frames:
        raise SystemExit("no poses estimated")
    rms = np.array([fr["rms_px"] for fr in frames])
    print(f"\nposed {len(frames)}/{len(files)} images, reprojection RMS median {np.median(rms):.2f} px, "
          f"max {rms.max():.2f} px")
    if cv_diffs:
        d = np.array(cv_diffs)
        print(f"vs cv2.solvePnP: rotation diff median {np.median(d[:, 0]):.4f} deg (max {d[:, 0].max():.4f}), "
              f"centre diff median {np.median(d[:, 1]):.3f} mm (max {d[:, 1].max():.3f})")

    out = a.out or a.dataset / "cameras.json"
    save_cameras(out, K, dist, size[0], size[1], frames)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
