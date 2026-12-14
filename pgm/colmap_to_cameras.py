"""COLMAP text model -> cameras.json in our metric frame (mm, Z up).

    python -m pgm.colmap_to_cameras data/bread
    python -m pgm.colmap_to_cameras data/bread --model data/bread/colmap/sparse_txt \
        --align-to data/bread/cameras.json --out data/bread/cameras_colmap.json

1. Read cameras.txt, images.txt and points3D.txt. COLMAP's intrinsics become an OpenCV K
   (cx, cy shifted by -0.5 px) and dist = [k1, k2, p1, p2, k3].
2. Similarity transform (Umeyama) from COLMAP's camera centres to ours (--align-to), over the
   photos both pose sets contain. Outliers above 3x the median residual are dropped once (--trim).
3. All COLMAP poses and 3D points are mapped into our frame:
       R_new = R_colmap @ Ra^T,  t_new = s * t_colmap - R_new @ ta.
4. Self-check: COLMAP's own 2D observations are reprojected with the converted cameras. The error
   must match the one COLMAP stored in points3D.txt; if it doesn't, a convention is wrong.

Writes --out (default <dataset>/cameras_colmap.json, all registered photos) and --points-out
(default <dataset>/points_colmap.ply, COLMAP's sparse points in our frame).

The metric scale comes from our marker poses, so an error in our focal length shows up as a scale
error of the whole result (a too small fx puts our cameras about that much too close). --calib-out saves
COLMAP's intrinsics as a calib.json; rerunning estimate_poses with it gives better-scaled marker poses.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .align import Similarity, centers, pose_errors, shared_frames, umeyama, umeyama_trimmed
from .camera import load_cameras, project, save_cameras
from .colmap_io import ColmapModel, read_model_txt
from .ply import write_ply


def colmap_frames(model: ColmapModel, image_prefix: str = "images/"):
    """(K, dist, W, H, frames) in COLMAP's frame. All images must share one camera."""
    cam_ids = {img.camera_id for img in model.images.values()}
    if len(cam_ids) != 1:
        raise SystemExit(f"the model has {len(cam_ids)} cameras; cameras.json holds one K "
                         "(run COLMAP with --ImageReader.single_camera 1, as pgm.run_colmap does)")
    cam = model.cameras[cam_ids.pop()]
    K, dist = cam.opencv()
    frames = [{"file": image_prefix + img.name, "R": img.R, "t": np.asarray(img.tvec, float)}
              for img in sorted(model.images.values(), key=lambda i: i.name)]
    return K, dist, cam.width, cam.height, frames


def transform_frames(frames: list[dict], sim: Similarity) -> list[dict]:
    out = []
    for f in frames:
        R, t = sim.pose(f["R"], f["t"])
        out.append({**f, "R": R, "t": t})
    return out


def align_to(frames: list[dict], ref: list[dict], trim: float = 3.0):
    """Similarity COLMAP -> ref frame from shared camera centres.

    Returns (similarity, shared colmap frames, shared ref frames, kept mask).
    """
    col, our = shared_frames(frames, ref)
    if len(col) < 3:
        raise SystemExit(f"only {len(col)} photos are in both pose sets; need at least 3 to align")
    if trim > 0:
        sim, keep = umeyama_trimmed(centers(col), centers(our), k=trim)
    else:
        sim, keep = umeyama(centers(col), centers(our)), np.ones(len(col), bool)
    return sim, col, our, keep


def reprojection_check(model: ColmapModel, frames_new: list[dict], sim: Similarity, K, dist,
                       image_prefix: str = "images/"):
    """Pixel errors of COLMAP's observations under the converted cameras, and COLMAP's stored errors."""
    if len(model.points.ids) == 0:
        return np.zeros(0), np.zeros(0)
    xyz = sim.points(model.points.xyz)
    index = {int(i): k for k, i in enumerate(model.points.ids)}
    by_file = {f["file"]: f for f in frames_new}
    errs = []
    for img in model.images.values():
        sel = img.point3d_ids >= 0
        if not sel.any():
            continue
        f = by_file[image_prefix + img.name]
        X = xyz[[index[int(p)] for p in img.point3d_ids[sel]]]
        uv = project(X, f["R"], f["t"], K, dist)
        errs.append(np.linalg.norm(uv - (img.xys[sel] - 0.5), axis=1))  # COLMAP -> OpenCV pixels
    return np.concatenate(errs), model.points.error


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--model", type=Path, help="COLMAP text model (default: <dataset>/colmap/sparse_txt)")
    ap.add_argument("--align-to", type=Path, help="cameras.json in the target frame (default: <dataset>/cameras.json)")
    ap.add_argument("--no-align", action="store_true", help="keep COLMAP's arbitrary frame and scale")
    ap.add_argument("--trim", type=float, default=3.0,
                    help="drop alignment outliers above this many times the median residual (0 = off)")
    ap.add_argument("--out", type=Path, help="default: <dataset>/cameras_colmap.json")
    ap.add_argument("--points-out", type=Path, help="default: <dataset>/points_colmap.ply")
    ap.add_argument("--calib-out", type=Path,
                    help="also write COLMAP's intrinsics as a calib.json (for estimate_poses --calib)")
    a = ap.parse_args(argv)

    model = read_model_txt(a.model or a.dataset / "colmap" / "sparse_txt")
    K, dist, W, H, frames = colmap_frames(model)
    print(f"COLMAP model: {len(frames)} images, {len(model.points.ids)} points, "
          f"fx {K[0, 0]:.1f} fy {K[1, 1]:.1f} cx {K[0, 2]:.1f} cy {K[1, 2]:.1f} (OpenCV pixels), "
          f"k1 {dist[0]:.4f} k2 {dist[1]:.4f}")

    sim = Similarity(1.0, np.eye(3), np.zeros(3))
    if not a.no_align:
        ref_path = a.align_to or a.dataset / "cameras.json"
        if not ref_path.exists():
            raise SystemExit(f"{ref_path} not found; pass --align-to or --no-align")
        ref = load_cameras(ref_path)["frames"]
        sim, col, our, keep = align_to(frames, ref, a.trim)
        aligned = transform_frames(col, sim)
        rot, dc = pose_errors(our, aligned)
        print(f"\nalignment to {ref_path}: {len(col)} shared photos, {keep.sum()} used, "
              f"scale {sim.s:.3f} mm per COLMAP unit")
        if not keep.all():
            print("  left out as outliers:", ", ".join(Path(f["file"]).name for f, k in zip(col, keep) if not k))
        print(f"  ours vs. COLMAP after alignment: rotation median {np.median(rot):.2f} deg, "
              f"max {rot.max():.2f} deg; centre median {np.median(dc):.1f} mm, max {dc.max():.1f} mm")
        for i in np.argsort(-dc)[:3]:
            print(f"    {Path(col[i]['file']).name:<20} {rot[i]:5.2f} deg {dc[i]:6.1f} mm")
    else:
        print("\nno alignment: poses stay in COLMAP's frame (arbitrary scale and orientation)")

    frames_new = transform_frames(frames, sim)
    C = centers(frames_new)
    r = np.linalg.norm(C, axis=1)
    elev = np.degrees(np.arcsin(np.clip(C[:, 2] / np.maximum(r, 1e-9), -1, 1)))
    print(f"\ncameras: distance to origin median {np.median(r):.1f} (min {r.min():.1f}, max {r.max():.1f}), "
          f"elevation {elev.min():.0f}..{elev.max():.0f} deg")

    err, colmap_err = reprojection_check(model, frames_new, sim, K, dist)
    if len(err):
        print(f"self-check: reprojection error of COLMAP's observations with the converted cameras: "
              f"mean {err.mean():.3f} px, median {np.median(err):.3f} px "
              f"(COLMAP's own: mean {colmap_err.mean():.3f} px)")
        if err.mean() > 2 * colmap_err.mean() + 0.5:
            print("  WARNING: much larger than COLMAP's own error; a convention is probably wrong")

    out = a.out or a.dataset / "cameras_colmap.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    save_cameras(out, K, dist, W, H, frames_new)
    print(f"wrote {out} ({len(frames_new)} photos)")
    if len(model.points.ids):
        pts = sim.points(model.points.xyz)
        near = np.abs(pts[:, 2]) < 2.0
        print(f"COLMAP points: {near.mean() * 100:.0f} % lie within 2 mm of Z = 0 (the screen plane)")
        p_out = a.points_out or a.dataset / "points_colmap.ply"
        write_ply(p_out, pts, model.points.rgb)
        print(f"wrote {p_out} ({len(pts)} points)")
    if a.calib_out:
        a.calib_out.parent.mkdir(parents=True, exist_ok=True)
        a.calib_out.write_text(json.dumps({"K": K.tolist(), "dist": dist.tolist(), "W": W, "H": H,
                                           "note": "intrinsics estimated by COLMAP (OpenCV pixel convention)"},
                                          indent=2))
        print(f"wrote {a.calib_out}")


if __name__ == "__main__":
    main()
