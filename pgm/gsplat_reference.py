"""Reference run "COLMAP + gsplat": standard 3DGS training with the gsplat library, scored like our trainer.

    modal run modal_app.py --dataset data/bread --method gsplat                  # -> data/bread/gsplat/
    modal run modal_app.py --dataset data/bread --method gsplat --run gsplat_hq --gpu H100 \
        --args "--scale 0.5 --iters 30000"

gsplat is CUDA only, so this runs on Modal. It follows the defaults of gsplat's
examples/simple_trainer.py, on the same data as pgm.train_splats:
- inputs: COLMAP's poses (cameras_colmap.json) and COLMAP's sparse points (points_colmap.ply: the
  bread and the background) as initialisation; the full undistorted photos, no masks; the train
  photos of split.json;
- training: gsplat's rasterization() and DefaultStrategy (the 3DGS densification schedule),
  0.8 L1 + 0.2 (1 - SSIM), Adam with simple_trainer's learning rates (positions decay to 1 %),
  SH degree up every 1000 steps, black background.
The test views are rendered full-frame and scored with pgm.train_splats.score_test_views, so the
numbers in eval.csv (inside the eroded mask) compare directly with our trainer's.
gsplat samples pixel (i, j) at (i + 0.5, j + 0.5), so cx and cy get +0.5.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from .camera import load_cameras
from .ply import read_ply
from .splats import init_from_points, save_ply
from .train_splats import load_view, scene_extent, score_test_views, ssim_loss_map


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--cameras", type=Path, help="default: DATASET/cameras_colmap.json")
    ap.add_argument("--points", type=Path, help="initial points, default: DATASET/points_colmap.ply")
    ap.add_argument("--masks", type=Path, help="default: DATASET/masks (only for scoring)")
    ap.add_argument("--split", type=Path, help="default: DATASET/split.json")
    ap.add_argument("--out", type=Path, help="default: DATASET/gsplat")
    ap.add_argument("--scale", type=float, default=0.25)
    ap.add_argument("--iters", type=int, default=7000)
    ap.add_argument("--sh-degree", type=int, default=3)
    ap.add_argument("--refine-stop", type=int, help="last densification step, default: iters / 2")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=500)
    a = ap.parse_args(argv)

    from gsplat import rasterization
    from gsplat.strategy import DefaultStrategy

    ds = a.dataset
    out = a.out or ds / "gsplat"
    masks_dir = a.masks or ds / "masks"
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = torch.device("cuda")

    cams = load_cameras(a.cameras or ds / "cameras_colmap.json")
    split = json.loads((a.split or ds / "split.json").read_text())
    by_file = {f["file"]: f for f in cams["frames"]}
    W, H = cams["W"], cams["H"]
    maps = cv2.initUndistortRectifyMap(cams["K"], cams["dist"], None, cams["K"], (W, H), cv2.CV_32FC1)
    views = [load_view(ds, cams, by_file[f], maps, masks_dir, a.scale, False, dev)[0] for f in split["train"]]
    w, h = views[0].full_size
    print(f"{len(views)} training views at {w}x{h} (full frame, no masks)")

    xyz, rgb = read_ply(a.points or ds / "points_colmap.ply")
    params = torch.nn.ParameterDict({k: torch.nn.Parameter(v.to(dev))
                                     for k, v in init_from_points(xyz, rgb, sh_degree=a.sh_degree).items()})
    extent = scene_extent([by_file[f] for f in split["train"]])
    lrs = {"means": 1.6e-4 * extent, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2, "sh0": 2.5e-3,
           "shN": 2.5e-3 / 20}
    optimizers = {k: torch.optim.Adam([{"params": params[k], "lr": lr, "name": k}], eps=1e-15) for k, lr in lrs.items()}
    sched = torch.optim.lr_scheduler.ExponentialLR(optimizers["means"], gamma=0.01 ** (1.0 / a.iters))
    strategy = DefaultStrategy(refine_stop_iter=a.refine_stop if a.refine_stop is not None else a.iters // 2)
    strategy.check_sanity(params, optimizers)
    state = strategy.initialize_state(scene_scale=extent)
    print(f"{len(xyz)} initial Gaussians from COLMAP's points, scene extent {extent:.0f}")

    black = torch.zeros(1, 3, device=dev)

    def rast(v, deg):
        K = v.K.clone()
        K[0, 2] += 0.5
        K[1, 2] += 0.5
        vm = torch.eye(4, device=dev)
        vm[:3, :3], vm[:3, 3] = v.R, v.t
        img, _, info = rasterization(params["means"], params["quats"], torch.exp(params["scales"]),
                                     torch.sigmoid(params["opacities"]), torch.cat([params["sh0"], params["shN"]], 1),
                                     vm[None], K[None], w, h, sh_degree=deg, packed=False, backgrounds=black)
        return img[0], info

    order, t0, log_loss = [], time.time(), []
    for step in range(a.iters):
        if not order:
            order = list(rng.permutation(len(views)))
        v = views[order.pop()]
        img, info = rast(v, min(step // 1000, a.sh_degree))
        loss = 0.8 * (img - v.image).abs().mean() + 0.2 * (1.0 - ssim_loss_map(img, v.image))
        strategy.step_pre_backward(params, optimizers, state, step, info)
        loss.backward()
        for opt in optimizers.values():
            opt.step()
            opt.zero_grad(set_to_none=True)
        sched.step()
        strategy.step_post_backward(params, optimizers, state, step, info, packed=False)
        log_loss.append(loss.item())
        if (step + 1) % a.log_every == 0 or step + 1 == a.iters:
            print(f"step {step + 1:5d}  loss {np.mean(log_loss):.4f}  gaussians {len(params['means']):7d}  "
                  f"{(step + 1) / (time.time() - t0):.1f} it/s", flush=True)
            log_loss = []
    train_s = time.time() - t0

    save_ply(out / "splats.ply", dict(params.items()))
    (out / "train.json").write_text(json.dumps({
        "method": "gsplat", "args": {k: str(x) if isinstance(x, Path) else x for k, x in vars(a).items()},
        "gaussians": len(params["means"]), "train_seconds": round(train_s), "train_views": len(views),
        "extent": extent}, indent=2))
    print(f"wrote {out / 'splats.ply'} ({len(params['means'])} Gaussians, trained in {train_s / 60:.1f} min)")
    score_test_views(ds, cams, [by_file[f] for f in split["test"]], maps, masks_dir, a.scale, out, dev,
                     lambda v: rast(v, a.sh_degree)[0])


if __name__ == "__main__":
    main()
