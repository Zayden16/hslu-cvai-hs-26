"""Part C: Gaussian projection, tile rasteriser and the training pipeline (CPU, synthetic scenes)."""
import csv
import json

import cv2
import numpy as np
import torch

from pgm import train_splats
from pgm.camera import project as project_points
from pgm.camera import save_cameras
from pgm.ply import write_ply
from pgm.rasterize import ALPHA_MAX, ALPHA_MIN, rasterize
from pgm.splats import LOW_PASS, covariance3d, project, render, rgb_to_sh0
from synth import look_at


def _t(x):
    return torch.as_tensor(np.asarray(x), dtype=torch.float32)


def test_render_centre_matches_point_projection():
    """A small Gaussian is drawn where pgm.camera.project puts its centre (pixel-centre convention)."""
    W, H = 64, 48
    K = np.array([[210.0, 0, 30.3], [0, 205.0, 22.6], [0, 0, 1]])
    R, t = look_at([60.0, -180.0, 70.0], [0, 0, 0], [0, 0, 1])
    X = np.array([[3.0, -4.0, 6.0]])
    splats = {"means": _t(X), "quats": _t([[1.0, 0, 0, 0]]), "scales": _t(np.log([[1.0, 1.0, 1.0]])),
              "opacities": _t([0.0]), "sh0": rgb_to_sh0(torch.ones(1, 1, 3)), "shN": torch.zeros(1, 0, 3)}
    img = render(splats, _t(K), _t(R), _t(t), W, H, 0, torch.zeros(3))["image"][..., 0].numpy()
    ys, xs = np.mgrid[:H, :W]
    centroid = np.array([(img * xs).sum(), (img * ys).sum()]) / img.sum()
    np.testing.assert_allclose(centroid, project_points(X, R, t, K, np.zeros(5))[0], atol=0.01)


def test_cov2d_matches_projected_samples():
    """The EWA 2D covariance equals the covariance of projected samples of the 3D Gaussian."""
    rng = np.random.default_rng(0)
    K = np.array([[900.0, 0, 320], [0, 880.0, 240], [0, 0, 1]])
    R, t = look_at([150.0, 120.0, 90.0], [5, -3, 2], [0, 0, 1])
    mean = np.array([12.0, -8.0, 4.0])
    quat = rng.normal(size=4)
    log_s = np.log([6.0, 2.5, 1.0])
    cov3 = covariance3d(_t([quat]), _t([log_s]))[0].double().numpy()
    samples = rng.multivariate_normal(mean, cov3, size=400_000)
    uv = project_points(samples, R, t, K, np.zeros(5))
    _, cov2d, _ = project(_t([mean]), _t(cov3[None]), _t(K), _t(R), _t(t), 640, 480, near=1.0)
    xx, xy, yy = cov2d[0].double().numpy()
    est = np.array([[xx, xy], [xy, yy]]) - LOW_PASS * np.eye(2)
    ref = np.cov(uv.T)
    assert np.linalg.norm(est - ref) / np.linalg.norm(ref) < 0.015


def _dense_composite(means2d, cov2d, colors, opac, depths, visible, W, H, bg):
    """Reference: every pixel against every visible Gaussian, sorted by depth, no tiles."""
    ys, xs = torch.meshgrid(torch.arange(H, dtype=torch.float32), torch.arange(W, dtype=torch.float32), indexing="ij")
    pix = torch.stack([xs.reshape(-1), ys.reshape(-1)], dim=-1)
    order = torch.argsort(depths)
    order = order[visible[order]]
    m, c, col, o = means2d[order], cov2d[order], colors[order], opac[order]
    det = c[:, 0] * c[:, 2] - c[:, 1] ** 2
    a, b, cc = c[:, 2] / det, -c[:, 1] / det, c[:, 0] / det
    d = pix[:, None, :] - m[None]
    power = -0.5 * (a * d[..., 0] ** 2 + cc * d[..., 1] ** 2) - b * d[..., 0] * d[..., 1]
    alpha = (o * torch.exp(power)).clamp(max=ALPHA_MAX)
    alpha = torch.where((power <= 0) & (alpha >= ALPHA_MIN), alpha, torch.zeros_like(alpha))
    trans = torch.cumprod(torch.cat([torch.ones(len(pix), 1), 1 - alpha], dim=1), dim=1)
    img = (alpha * trans[:, :-1]) @ col + trans[:, -1:] * bg
    return img.reshape(H, W, -1), (1 - trans[:, -1]).reshape(H, W)


def test_tiled_rasteriser_matches_dense_compositing():
    """Tiles, depth sorting, grouping and chunking change nothing: image, alpha and gradients match."""
    g = torch.Generator().manual_seed(1)
    n, W, H = 160, 53, 41
    means2d = torch.rand(n, 2, generator=g) * torch.tensor([W + 20.0, H + 20.0]) - 10
    ang = torch.rand(n, generator=g) * np.pi
    s = torch.exp(torch.rand(n, 2, generator=g) * 3.0 - 0.7)  # 0.5 .. 10 px
    ca, sa = torch.cos(ang), torch.sin(ang)
    cov2d = torch.stack([ca ** 2 * s[:, 0] ** 2 + sa ** 2 * s[:, 1] ** 2, ca * sa * (s[:, 0] ** 2 - s[:, 1] ** 2),
                         sa ** 2 * s[:, 0] ** 2 + ca ** 2 * s[:, 1] ** 2], dim=-1)
    colors = torch.rand(n, 3, generator=g)
    opac = torch.rand(n, generator=g) * 0.95 + 0.003
    depths = torch.rand(n, generator=g) * 100
    visible = torch.rand(n, generator=g) > 0.1
    bg = torch.tensor([0.2, 0.5, 0.9])
    leaves = [x.clone().requires_grad_(True) for x in (means2d, cov2d, colors, opac)]
    weights = torch.rand(H, W, 3, generator=g)

    results = []
    for fn in (lambda *x: rasterize(*x, depths, W, H, bg, visible=visible, budget=3000)[:2],
               lambda *x: _dense_composite(*x, depths, visible, W, H, bg)):
        for x in leaves:
            x.grad = None
        img, alpha = fn(*leaves)
        ((img * weights).sum() + alpha.sum()).backward()
        results.append((img.detach(), alpha.detach(), [x.grad.clone() for x in leaves]))
    (img_t, alpha_t, grads_t), (img_d, alpha_d, grads_d) = results
    torch.testing.assert_close(img_t, img_d, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(alpha_t, alpha_d, atol=1e-5, rtol=1e-4)
    for gt, gd in zip(grads_t, grads_d):
        torch.testing.assert_close(gt, gd, atol=1e-4, rtol=1e-3)


def test_training_reproduces_held_out_views(tmp_path):
    """End to end on a small synthetic dataset: train from sparse points, then score the test views."""
    rng = np.random.default_rng(0)
    n = 300  # teacher: coloured Gaussians on a sphere of radius 20 mm, resting on Z = 0
    k = np.arange(n) + 0.5
    z = 1 - 2 * k / n
    phi = np.pi * (1 + 5 ** 0.5) * k
    dirs = np.stack([np.sqrt(1 - z * z) * np.cos(phi), np.sqrt(1 - z * z) * np.sin(phi), z], axis=1)
    means = 20 * dirs + [0, 0, 20]
    teacher = {"means": _t(means), "quats": _t(np.tile([1.0, 0, 0, 0], (n, 1))),
               "scales": torch.full((n, 3), float(np.log(2.5))), "opacities": torch.full((n,), 3.0),
               "sh0": rgb_to_sh0(_t(0.5 + 0.4 * dirs))[:, None, :], "shN": torch.zeros(n, 0, 3)}

    W = H = 96
    K = np.array([[170.0, 0, 47.5], [0, 170.0, 47.5], [0, 0, 1]])
    (tmp_path / "images").mkdir()
    (tmp_path / "masks").mkdir()
    frames = []
    for i, (el, az) in enumerate([(e, a) for e in (25, 55) for a in range(0, 360, 45)]):
        e, a = np.radians([el, az])
        C = 150 * np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)]) + [0, 0, 20]
        R, t = look_at(C, [0, 0, 20], [0, 0, 1])
        out = render(teacher, _t(K), _t(R), _t(t), W, H, 0, torch.tensor([0.3, 0.3, 0.3]))
        rgb = (out["image"].clamp(0, 1).numpy() * 255 + 0.5).astype(np.uint8)
        cv2.imwrite(str(tmp_path / "images" / f"v{i:02d}.png"), rgb[..., ::-1])
        cv2.imwrite(str(tmp_path / "masks" / f"v{i:02d}.png"), (out["alpha"].numpy() > 0.5).astype(np.uint8) * 255)
        frames.append({"file": f"images/v{i:02d}.png", "R": R, "t": t})
    save_cameras(tmp_path / "cameras_colmap.json", K, np.zeros(5), W, H, frames)
    files = [f["file"] for f in frames]
    (tmp_path / "split.json").write_text(json.dumps({"train": [f for i, f in enumerate(files) if i % 4],
                                                     "test": files[::4]}))
    sparse = means[rng.choice(n, 80, replace=False)] + rng.normal(scale=1.0, size=(80, 3))
    write_ply(tmp_path / "points.ply", sparse, np.full((80, 3), 128))

    train_splats.main([str(tmp_path), "--iters", "500", "--densify-from", "100", "--densify-until", "350",
                       "--scale", "1", "--device", "cpu", "--log-every", "1000"])
    with open(tmp_path / "splats" / "eval.csv") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 4
    assert np.mean([float(r["psnr_mask"]) for r in rows]) > 30.0
