"""Train 3D Gaussian splats on a dataset (Part C), then render and score the test photos.

    python -m pgm.train_splats data/bread                      # -> data/bread/splats/
    python -m pgm.train_splats data/bread --iters 2000 --scale 0.125   # quick look

Inputs (from Part B): cameras_colmap.json, points.ply (initialisation), masks/, split.json.
Only the photos in split.json's "train" list are used for training.

Training follows Kerbl et al. 2023:
- loss 0.8 L1 + 0.2 (1 - SSIM), Adam with the paper's learning rates (positions scaled by the
  scene extent and decayed exponentially), spherical harmonics up one degree every 1000 steps;
- densification every 100 steps between --densify-from and --densify-until: Gaussians whose mean
  2D position gradient exceeds 2e-4 (in NDC units) are cloned if small and split in two if large;
- pruning of nearly transparent (opacity < 0.005) and very large Gaussians; opacities are reset
  to 0.01 every 3000 steps.

Masked training: the photos are undistorted, scaled by --scale and cropped to the object's mask
(plus a margin). Pixels outside the mask are replaced by a random background colour that the
render uses too, so the background must stay transparent. Only the object gets Gaussians.

Outputs in --out: splats.ply (3DGS layout, mm), train.json, eval/renders/*.png (test views,
full frame at the training scale, white background), eval/gt/{images,masks} (the same views,
undistorted), eval.csv. Scored with pgm.evaluate images inside the mask shrunk by EVAL_ERODE
pixels; PSNR/SSIM inside the mask are the comparable numbers (the background is not modelled).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from . import evaluate
from .camera import load_cameras
from .estimate_poses import scale_intrinsics
from .ply import read_ply
from .splats import NAMES, init_from_points, quat_to_rotmat, render, save_ply

EVAL_ERODE = 2  # px at the render size: the mask's edge pixels mix bread and background


@dataclass
class View:
    name: str
    image: torch.Tensor  # (h, w, 3) RGB in [0, 1]
    mask: torch.Tensor  # (h, w) bool
    K: torch.Tensor
    R: torch.Tensor
    t: torch.Tensor
    full_size: tuple[int, int]  # (w, h) of the uncropped view at the training scale


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def load_view(dataset: Path, cams: dict, frame: dict, maps, masks_dir: Path, scale: float, crop: bool,
              device) -> tuple[View, np.ndarray, np.ndarray]:
    """Undistorted, scaled (and optionally cropped) photo and mask. Also returns the uint8 BGR image and mask."""
    W, H = cams["W"], cams["H"]
    img = cv2.imread(str(dataset / frame["file"]))
    stem = Path(frame["file"]).stem
    mask = cv2.imread(str(masks_dir / f"{stem}.png"), cv2.IMREAD_GRAYSCALE)
    if img is None or mask is None:
        raise SystemExit(f"missing photo or mask for {stem}")
    if img.shape[:2] != (H, W):
        raise SystemExit(f"{stem} is {img.shape[1]}x{img.shape[0]}, cameras say {W}x{H}")
    img = cv2.remap(img, *maps, cv2.INTER_LINEAR)
    mask = cv2.remap(mask, *maps, cv2.INTER_NEAREST)
    w, h = round(W * scale), round(H * scale)
    K = scale_intrinsics(cams["K"], (W, H), (w, h))
    if (w, h) != (W, H):
        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_AREA)
    mask = (mask > 127).astype(np.uint8) * 255
    img_c, mask_c = img, mask
    if crop:
        ys, xs = np.nonzero(mask)
        if len(xs) == 0:
            raise SystemExit(f"empty mask for {stem}")
        m = max(8, round(0.1 * max(np.ptp(xs), np.ptp(ys))))
        x0, x1 = max(0, xs.min() - m), min(w, xs.max() + 1 + m)
        y0, y1 = max(0, ys.min() - m), min(h, ys.max() + 1 + m)
        img_c, mask_c = img[y0:y1, x0:x1], mask[y0:y1, x0:x1]
        K = K.copy()
        K[0, 2] -= x0
        K[1, 2] -= y0
    f32 = lambda a: torch.as_tensor(np.asarray(a, np.float32), device=device)  # noqa: E731
    view = View(stem, f32(cv2.cvtColor(img_c, cv2.COLOR_BGR2RGB) / 255.0), torch.as_tensor(mask_c > 0, device=device),
                f32(K), f32(frame["R"]), f32(frame["t"]), (w, h))
    return view, img, mask


def ssim_loss_map(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Mean SSIM of two (H, W, 3) images in [0, 1], same definition as pgm.metrics.ssim."""
    x, y = a.permute(2, 0, 1)[None], b.permute(2, 0, 1)[None]
    g = torch.arange(11, dtype=a.dtype, device=a.device) - 5
    g = torch.exp(-g * g / (2 * 1.5 ** 2))
    g = g / g.sum()
    win = (g[:, None] * g[None, :]).expand(3, 1, 11, 11)
    f = lambda z: F.conv2d(F.pad(z, (5, 5, 5, 5), mode="reflect"), win, groups=3)  # noqa: E731
    mx, my = f(x), f(y)
    sxx, syy, sxy = f(x * x) - mx * mx, f(y * y) - my * my, f(x * y) - mx * my
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return (((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx * mx + my * my + c1) * (sxx + syy + c2))).mean()


class Trainer:
    """Parameters, Adam state and densification statistics of one scene."""

    LR = {"quats": 1e-3, "scales": 5e-3, "opacities": 5e-2, "sh0": 2.5e-3, "shN": 2.5e-3 / 20}

    def __init__(self, init: dict, extent: float, iters: int, device):
        self.extent, self.iters = extent, iters
        self.lr_means = (1.6e-4 * extent, 1.6e-6 * extent)
        self.params = {k: torch.nn.Parameter(v.to(device)) for k, v in init.items()}
        self.opt = torch.optim.Adam([{"params": [self.params[k]], "name": k,
                                      "lr": self.lr_means[0] if k == "means" else self.LR[k]} for k in NAMES],
                                    eps=1e-15)
        self._reset_stats()

    def _reset_stats(self):
        n, dev = len(self.params["means"]), self.params["means"].device
        self.grad_acc = torch.zeros(n, device=dev)
        self.grad_cnt = torch.zeros(n, device=dev)

    def set_lr(self, it: int):
        a, b = self.lr_means
        lr = math.exp(math.log(a) + (math.log(b) - math.log(a)) * min(it / self.iters, 1.0))
        for g in self.opt.param_groups:
            if g["name"] == "means":
                g["lr"] = lr

    def _swap(self, name: str, value: torch.Tensor, state_fn):
        """Replace a parameter tensor, transforming its Adam moments with state_fn."""
        group = next(g for g in self.opt.param_groups if g["name"] == name)
        old = group["params"][0]
        state = self.opt.state.pop(old, None)
        new = torch.nn.Parameter(value)
        if state:
            for k in ("exp_avg", "exp_avg_sq"):
                state[k] = state_fn(state[k])
            self.opt.state[new] = state
        group["params"][0] = new
        self.params[name] = new

    def keep(self, mask: torch.Tensor):
        for k in NAMES:
            self._swap(k, self.params[k].detach()[mask], lambda s: s[mask])

    def append(self, new: dict):
        for k in NAMES:
            v = new[k]
            self._swap(k, torch.cat([self.params[k].detach(), v]), lambda s, v=v: torch.cat([s, torch.zeros_like(v)]))

    def add_stats(self, grad2d: torch.Tensor, visible: torch.Tensor):
        n = torch.linalg.norm(grad2d[visible], dim=-1)
        self.grad_acc[visible] += n
        self.grad_cnt[visible] += 1

    def densify(self, grad_thresh: float, percent_dense: float, prune_big: bool) -> tuple[int, int, int]:
        """Clone small and split large Gaussians with a high mean 2D gradient; prune transparent/huge ones."""
        p = {k: v.detach() for k, v in self.params.items()}
        grads = self.grad_acc / self.grad_cnt.clamp_min(1)
        high = grads >= grad_thresh
        size = torch.exp(p["scales"]).max(dim=1).values
        small = size <= percent_dense * self.extent
        clone, split = high & small, high & ~small
        prune = torch.sigmoid(p["opacities"]) < 0.005
        if prune_big:
            prune |= size > 0.1 * self.extent

        new = {k: v[clone] for k, v in p.items()}
        n_split = int(split.sum())
        if n_split:
            std = torch.exp(p["scales"][split]).repeat(2, 1)
            rot = quat_to_rotmat(p["quats"][split]).repeat(2, 1, 1)
            offs = (rot @ (torch.randn_like(std) * std)[..., None]).squeeze(-1)
            halves = {k: v[split].repeat(2, *([1] * (v.dim() - 1))) for k, v in p.items()}
            halves["means"] = halves["means"] + offs
            halves["scales"] = halves["scales"] - math.log(1.6)
            new = {k: torch.cat([new[k], halves[k]]) for k in NAMES}
        self.keep(~(split | prune))
        self.append(new)
        self._reset_stats()
        return int(clone.sum()), n_split, int((prune & ~split).sum())

    def reset_opacity(self, value: float = 0.01):
        o = self.params["opacities"].detach().clamp(max=math.log(value / (1 - value)))
        self._swap("opacities", o, torch.zeros_like)


def scene_extent(frames: list[dict]) -> float:
    """3DGS's scene size: 1.1 x the largest camera distance from the cameras' centroid."""
    C = np.array([-np.asarray(f["R"]).T @ np.asarray(f["t"]) for f in frames])
    return 1.1 * float(np.linalg.norm(C - C.mean(0), axis=1).max())


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--cameras", type=Path, help="default: DATASET/cameras_colmap.json")
    ap.add_argument("--points", type=Path, help="initial points, default: DATASET/points.ply")
    ap.add_argument("--masks", type=Path, help="default: DATASET/masks")
    ap.add_argument("--split", type=Path, help="default: DATASET/split.json")
    ap.add_argument("--out", type=Path, help="default: DATASET/splats")
    ap.add_argument("--scale", type=float, default=0.25, help="image scale for training and test renders")
    ap.add_argument("--iters", type=int, default=7000)
    ap.add_argument("--sh-degree", type=int, default=3)
    ap.add_argument("--densify-from", type=int, default=500)
    ap.add_argument("--densify-until", type=int, help="default: iters / 2")
    ap.add_argument("--grad-thresh", type=float, default=2e-4)
    ap.add_argument("--opacity-reset", type=int, default=3000)
    ap.add_argument("--device", default="auto", help="auto, cpu, mps or cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=100)
    a = ap.parse_args(argv)

    ds = a.dataset
    cams_path = a.cameras or ds / "cameras_colmap.json"
    masks_dir = a.masks or ds / "masks"
    out = a.out or ds / "splats"
    until = a.densify_until if a.densify_until is not None else a.iters // 2
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = pick_device(a.device)

    cams = load_cameras(cams_path)
    split = json.loads((a.split or ds / "split.json").read_text())
    by_file = {f["file"]: f for f in cams["frames"]}
    missing = [f for f in split["train"] + split["test"] if f not in by_file]
    if missing:
        raise SystemExit(f"no pose in {cams_path} for {', '.join(missing)}")
    W, H = cams["W"], cams["H"]
    maps = cv2.initUndistortRectifyMap(cams["K"], cams["dist"], None, cams["K"], (W, H), cv2.CV_32FC1)

    t0 = time.time()
    views = [load_view(ds, cams, by_file[f], maps, masks_dir, a.scale, True, dev)[0] for f in split["train"]]
    full = views[0].full_size
    print(f"{len(views)} training views at {full[0]}x{full[1]}, cropped to the object "
          f"(mean {np.mean([v.image.shape[1] * v.image.shape[0] for v in views]) / 1e3:.0f} kpx), "
          f"loaded in {time.time() - t0:.0f} s; device {dev}")

    xyz, rgb = read_ply(a.points or ds / "points.ply")
    extent = scene_extent([by_file[f] for f in split["train"]])
    tr = Trainer(init_from_points(xyz, rgb, sh_degree=a.sh_degree), extent, a.iters, dev)
    print(f"{len(xyz)} initial Gaussians from {a.points or ds / 'points.ply'}, scene extent {extent:.0f}")

    ndc = torch.tensor([full[0] / 2, full[1] / 2], device=dev)
    deg, order, t0, log_loss = 0, [], time.time(), []
    for it in range(1, a.iters + 1):
        tr.set_lr(it)
        if it % 1000 == 0:
            deg = min(deg + 1, a.sh_degree)
        if not order:
            order = list(rng.permutation(len(views)))
        v = views[order.pop()]
        h, w = v.mask.shape
        bg = torch.rand(3, device=dev)
        r = render(tr.params, v.K, v.R, v.t, w, h, deg, bg)
        r["means2d"].retain_grad()
        target = torch.where(v.mask[..., None], v.image, bg)
        loss = 0.8 * (r["image"] - target).abs().mean() + 0.2 * (1.0 - ssim_loss_map(r["image"], target))
        loss.backward()
        with torch.no_grad():
            if it < until:
                # Gradient in NDC units of a full-frame mean loss (the crop's loss is a mean over fewer pixels).
                g = r["means2d"].grad * ndc * (w * h / (full[0] * full[1]))
                tr.add_stats(g, r["visible"])
            tr.opt.step()
            tr.opt.zero_grad(set_to_none=True)
            if a.densify_from < it < until and it % 100 == 0:
                c, s, p = tr.densify(a.grad_thresh, 0.01, prune_big=it > a.opacity_reset)
                if it % a.log_every == 0:
                    print(f"        densify: +{c} cloned, {s} split, -{p} pruned")
            if it < until and it % a.opacity_reset == 0:
                tr.reset_opacity()
                print("        opacities reset to 0.01")
        log_loss.append(loss.item())
        if it % a.log_every == 0 or it == a.iters:
            print(f"step {it:5d}  loss {np.mean(log_loss):.4f}  gaussians {len(tr.params['means']):7d}  "
                  f"sh {deg}  {it / (time.time() - t0):.1f} it/s", flush=True)
            log_loss = []
    train_s = time.time() - t0

    with torch.no_grad():
        keep = torch.sigmoid(tr.params["opacities"]) >= 0.005
        tr.keep(keep)
    save_ply(out / "splats.ply", tr.params)
    (out / "train.json").write_text(json.dumps({
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
        "gaussians": len(tr.params["means"]), "train_seconds": round(train_s), "device": str(dev),
        "train_views": len(views), "extent": extent}, indent=2))
    print(f"wrote {out / 'splats.ply'} ({len(tr.params['means'])} Gaussians, trained in {train_s / 60:.1f} min)")

    white = torch.ones(3, device=dev)
    score_test_views(ds, cams, [by_file[f] for f in split["test"]], maps, masks_dir, a.scale, out, dev,
                     lambda v: render(tr.params, v.K, v.R, v.t, *v.full_size, a.sh_degree, white)["image"])


def score_test_views(ds: Path, cams: dict, frames: list[dict], maps, masks_dir: Path, scale: float, out: Path, device,
                     render_fn) -> None:
    """Render each test view full-frame with render_fn(View) -> (H, W, 3) in [0, 1], write the renders and the
    undistorted photos and masks under out/eval, and score them inside the eroded mask (out/eval.csv)."""
    rend_dir, gt_dir = out / "eval" / "renders", out / "eval" / "gt"
    for d in (rend_dir, gt_dir / "images", gt_dir / "masks"):
        d.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for f in frames:
            v, img, mask = load_view(ds, cams, f, maps, masks_dir, scale, False, device)
            rgb8 = (render_fn(v).clamp(0, 1) * 255 + 0.5).byte().cpu().numpy()
            cv2.imwrite(str(rend_dir / f"{v.name}.png"), cv2.cvtColor(rgb8, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(gt_dir / "images" / f"{v.name}.png"), img)
            cv2.imwrite(str(gt_dir / "masks" / f"{v.name}.png"), mask)
    print(f"test views: renders in {rend_dir}, undistorted photos in {gt_dir}")
    evaluate.main(["images", str(rend_dir), str(gt_dir), "--masks", str(gt_dir / "masks"), "--erode", str(EVAL_ERODE),
                   "--csv", str(out / "eval.csv")])


if __name__ == "__main__":
    main()
