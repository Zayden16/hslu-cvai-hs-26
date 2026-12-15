"""Evaluation: pose error, mask IoU, image quality (PSNR/SSIM), and the train/test split.

    python -m pgm.evaluate poses data/bread/cameras_colmap.json data/bread/cameras.json
    python -m pgm.evaluate masks data/synth/masks data/synth/truth/masks
    python -m pgm.evaluate split data/bread --every 8
    python -m pgm.evaluate images renders/ data/bread --split data/bread/split.json [--masks data/bread/masks]

poses:  aligns EST to REF with a similarity (Umeyama on the camera centres of shared photos, like
        colmap_to_cameras), then reports per photo the rotation difference (deg) and the camera
        centre distance (REF units). --no-align compares them as they are.
masks:  IoU of every predicted mask with the reference mask of the same name.
split:  every n-th photo (sorted by name, starting with the first) becomes a test photo. The
        Gaussian splat trainer must not see test photos; PSNR/SSIM are measured on them only.
images: PSNR and SSIM of rendered images against the photos with the same file stem. Photos are
        resized to the render size if they differ. With --masks, PSNR and SSIM are also given inside
        the mask. --erode N drops a band of N pixels along the mask's edge: those pixels mix object
        and background, so a render on a different background would be penalised there.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from .align import centers, pose_errors, shared_frames, umeyama, umeyama_trimmed
from .calibrate import list_images
from .camera import load_cameras
from .colmap_to_cameras import transform_frames
from .metrics import iou, psnr, ssim


def cmd_poses(a) -> None:
    ref, est = load_cameras(a.ref)["frames"], load_cameras(a.est)["frames"]
    r, e = shared_frames(ref, est)
    if len(r) < (0 if a.no_align else 3):
        raise SystemExit(f"only {len(r)} photos in common")
    print(f"{len(r)} photos in common ({len(ref)} in {a.ref.name}, {len(est)} in {a.est.name})")
    if not a.no_align:
        if a.trim > 0:
            sim, keep = umeyama_trimmed(centers(e), centers(r), k=a.trim)
            if not keep.all():
                print("left out of the alignment:", ", ".join(Path(f["file"]).name for f, k in zip(e, keep) if not k))
        else:
            sim = umeyama(centers(e), centers(r))
        e = transform_frames(e, sim)
        print(f"similarity EST -> REF: scale {sim.s:.4f}, rotation "
              f"{np.degrees(np.arccos(np.clip((np.trace(sim.R) - 1) / 2, -1, 1))):.2f} deg, "
              f"shift {np.linalg.norm(sim.t):.2f}")
    rot, dc = pose_errors(r, e)
    order = np.argsort(-dc)
    print(f"\n{'photo':<22} {'rot deg':>8} {'centre':>8}")
    for i in order[:a.top]:
        print(f"{Path(r[i]['file']).name:<22} {rot[i]:8.3f} {dc[i]:8.2f}")
    if len(order) > a.top:
        print(f"... ({len(order) - a.top} more, see --csv)")
    print(f"\nrotation: median {np.median(rot):.3f} deg, mean {rot.mean():.3f}, max {rot.max():.3f}")
    print(f"centre:   median {np.median(dc):.2f}, mean {dc.mean():.2f}, max {dc.max():.2f}")
    if a.csv:
        with open(a.csv, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["file", "rot_deg", "centre_dist"])
            for f, x, y in zip(r, rot, dc):
                w.writerow([f["file"], f"{x:.4f}", f"{y:.4f}"])
        print(f"wrote {a.csv}")


def cmd_masks(a) -> None:
    vals = []
    for p in sorted(a.pred.glob("*.png")):
        t = cv2.imread(str(a.ref / p.name), cv2.IMREAD_GRAYSCALE)
        m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if t is None:
            continue
        if t.shape != m.shape:
            t = cv2.resize(t, (m.shape[1], m.shape[0]), interpolation=cv2.INTER_NEAREST)
        vals.append((p.stem, iou(m > 127, t > 127)))
    if not vals:
        raise SystemExit("no mask pairs found")
    v = np.array([x for _, x in vals])
    for name, x in sorted(vals, key=lambda z: z[1])[:a.top]:
        print(f"{name:<22} IoU {x:.4f}")
    print(f"\n{len(v)} masks: IoU median {np.median(v):.4f}, mean {v.mean():.4f}, min {v.min():.4f}")


def cmd_split(a) -> None:
    files = [f"images/{p.name}" for p in list_images(a.dataset / "images")]
    test = files[::a.every]
    train = [f for f in files if f not in set(test)]
    out = a.out or a.dataset / "split.json"
    out.write_text(json.dumps({"every": a.every, "train": train, "test": test}, indent=2))
    print(f"wrote {out}: {len(train)} train, {len(test)} test photos ({', '.join(Path(f).name for f in test)})")


def cmd_images(a) -> None:
    renders = {p.stem: p for p in list_images(a.renders)}
    if a.split:
        wanted = {Path(f).stem for f in json.loads(a.split.read_text())["test"]}
        renders = {k: v for k, v in renders.items() if k in wanted}
    photos = {p.stem: p for p in list_images(a.dataset / "images")}
    rows = []
    for stem, rp in sorted(renders.items()):
        if stem not in photos:
            print(f"  {rp.name}: no photo with this name, skipped")
            continue
        r = cv2.imread(str(rp))
        g = cv2.imread(str(photos[stem]))
        if g.shape != r.shape:
            g = cv2.resize(g, (r.shape[1], r.shape[0]), interpolation=cv2.INTER_AREA)
        row = {"photo": stem, "psnr": psnr(r, g), "ssim": ssim(r, g)}
        if a.masks:
            m = cv2.imread(str(a.masks / f"{stem}.png"), cv2.IMREAD_GRAYSCALE)
            if m is not None:
                m = cv2.resize(m, (r.shape[1], r.shape[0]), interpolation=cv2.INTER_NEAREST)
                if a.erode:
                    m = cv2.erode(m, np.ones((3, 3), np.uint8), iterations=a.erode)
                m = m > 127
                row["psnr_mask"] = psnr(r, g, mask=m)
                row["ssim_mask"] = ssim(r, g, mask=m)
        rows.append(row)
        print(f"  {stem:<22} PSNR {row['psnr']:6.2f} dB  SSIM {row['ssim']:.4f}"
              + (f"  PSNR(mask) {row['psnr_mask']:6.2f} dB  SSIM(mask) {row['ssim_mask']:.4f}"
                 if "psnr_mask" in row else ""))
    if not rows:
        raise SystemExit("no render/photo pairs found")
    for key in ("psnr", "ssim", "psnr_mask", "ssim_mask"):
        v = [r[key] for r in rows if key in r]
        if v:
            print(f"{key:>9}: mean {np.mean(v):.4f} over {len(v)} images")
    if a.csv:
        with open(a.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["photo", "psnr", "ssim", "psnr_mask", "ssim_mask"])
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {a.csv}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("poses", help="pose error of EST against REF")
    p.add_argument("ref", type=Path)
    p.add_argument("est", type=Path)
    p.add_argument("--no-align", action="store_true")
    p.add_argument("--trim", type=float, default=0.0, help="drop alignment outliers above k x median (0 = off)")
    p.add_argument("--top", type=int, default=10, help="rows to print (worst first)")
    p.add_argument("--csv", type=Path)
    p.set_defaults(func=cmd_poses)

    p = sub.add_parser("masks", help="IoU of predicted masks against reference masks")
    p.add_argument("pred", type=Path)
    p.add_argument("ref", type=Path)
    p.add_argument("--top", type=int, default=5)
    p.set_defaults(func=cmd_masks)

    p = sub.add_parser("split", help="write split.json (train/test photos)")
    p.add_argument("dataset", type=Path)
    p.add_argument("--every", type=int, default=8)
    p.add_argument("--out", type=Path)
    p.set_defaults(func=cmd_split)

    p = sub.add_parser("images", help="PSNR/SSIM of renders against photos")
    p.add_argument("renders", type=Path, help="folder of rendered images, named like the photos")
    p.add_argument("dataset", type=Path)
    p.add_argument("--split", type=Path, help="only the test photos of this split.json")
    p.add_argument("--masks", type=Path, help="mask folder for an extra PSNR and SSIM inside the object")
    p.add_argument("--erode", type=int, default=0,
                   help="shrink the masks by this many pixels (at the render size) before scoring")
    p.add_argument("--csv", type=Path)
    p.set_defaults(func=cmd_images)

    a = ap.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
