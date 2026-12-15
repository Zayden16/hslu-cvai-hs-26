"""3D Gaussians: parameters, spherical harmonics, projection to the image (EWA splatting), 3DGS .ply I/O.

A scene is a dict of tensors (Kerbl et al. 2023 parameterisation):
    means      (N, 3)      centres, world frame (mm)
    quats      (N, 4)      rotation as a quaternion (w, x, y, z), not necessarily normalised
    scales     (N, 3)      log of the standard deviations along the Gaussian's own axes
    opacities  (N,)        logit of the opacity
    sh0        (N, 1, 3)   spherical harmonics, degree 0 (the base colour)
    shN        (N, 15, 3)  spherical harmonics, degrees 1..3 (view-dependent colour)

Cameras follow cameras.json: x_cam = R @ X + t, OpenCV axes (x right, y down, z forward), integer
pixel coordinates are pixel centres. The projection is a pinhole: undistort the photos first.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from plyfile import PlyData, PlyElement

from .rasterize import rasterize

SH_C0 = 0.28209479177387814
SH_C1 = 0.4886025119029199
SH_C2 = (1.0925484305920792, -1.0925484305920792, 0.31539156525252005, -1.0925484305920792, 0.5462742152960396)
SH_C3 = (-0.5900435899266435, 2.890611442640554, -0.4570457994644658, 0.3731763325901154, -0.4570457994644658,
         1.445305721320277, -0.5900435899266435)
LOW_PASS = 0.3  # px^2 added to every 2D covariance, so a Gaussian covers at least about one pixel
NAMES = ("means", "quats", "scales", "opacities", "sh0", "shN")


def rgb_to_sh0(rgb: torch.Tensor) -> torch.Tensor:
    """Colour in [0, 1] -> degree-0 coefficient."""
    return (rgb - 0.5) / SH_C0


def eval_sh(degree: int, sh: torch.Tensor, dirs: torch.Tensor) -> torch.Tensor:
    """Colour (N, 3) seen along unit directions dirs (N, 3), from coefficients sh (N, >=(degree+1)^2, 3)."""
    out = SH_C0 * sh[:, 0]
    if degree < 1:
        return out
    x, y, z = (dirs[:, i:i + 1] for i in range(3))
    out = out - SH_C1 * y * sh[:, 1] + SH_C1 * z * sh[:, 2] - SH_C1 * x * sh[:, 3]
    if degree < 2:
        return out
    xx, yy, zz, xy, yz, xz = x * x, y * y, z * z, x * y, y * z, x * z
    out = (out + SH_C2[0] * xy * sh[:, 4] + SH_C2[1] * yz * sh[:, 5] + SH_C2[2] * (2 * zz - xx - yy) * sh[:, 6]
           + SH_C2[3] * xz * sh[:, 7] + SH_C2[4] * (xx - yy) * sh[:, 8])
    if degree < 3:
        return out
    return (out + SH_C3[0] * y * (3 * xx - yy) * sh[:, 9] + SH_C3[1] * xy * z * sh[:, 10]
            + SH_C3[2] * y * (4 * zz - xx - yy) * sh[:, 11] + SH_C3[3] * z * (2 * zz - 3 * xx - 3 * yy) * sh[:, 12]
            + SH_C3[4] * x * (4 * zz - xx - yy) * sh[:, 13] + SH_C3[5] * z * (xx - yy) * sh[:, 14]
            + SH_C3[6] * x * (xx - 3 * yy) * sh[:, 15])


def quat_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    """Quaternions (N, 4) as (w, x, y, z), normalised here -> rotation matrices (N, 3, 3)."""
    w, x, y, z = F.normalize(q, dim=-1).unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], dim=-1).reshape(-1, 3, 3)


def covariance3d(quats: torch.Tensor, log_scales: torch.Tensor) -> torch.Tensor:
    """Sigma = R S S^T R^T, shape (N, 3, 3)."""
    M = quat_to_rotmat(quats) * torch.exp(log_scales)[:, None, :]  # R @ diag(s)
    return M @ M.transpose(1, 2)


def project(means: torch.Tensor, cov3d: torch.Tensor, K: torch.Tensor, R: torch.Tensor, t: torch.Tensor,
            W: int, H: int, near: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project 3D Gaussians into a pinhole camera.

    Returns the 2D centres (N, 2) in pixels, the 2D covariances (N, 3) as (xx, xy, yy) in px^2, and the
    depths (N,). The covariance is the EWA approximation Sigma' = J W Sigma W^T J^T, with W the
    camera rotation and J the Jacobian of the perspective projection at the centre (Zwicker et al.
    2002). Gaussians with depth <= near get meaningless values; the caller culls them by depth.
    """
    pc = means @ R.T + t
    x, y, z = pc.unbind(-1)
    z = z.clamp_min(near)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    u, v = x / z, y / z
    means2d = torch.stack([fx * u + cx, fy * v + cy], dim=-1)
    # J is evaluated at a clamped direction, so Gaussians far outside the view do not blow up.
    tu = u.clamp((-0.15 * W - cx) / fx, (1.15 * W - cx) / fx)
    tv = v.clamp((-0.15 * H - cy) / fy, (1.15 * H - cy) / fy)
    zero = torch.zeros_like(z)
    J = torch.stack([fx / z, zero, -fx * tu / z, zero, fy / z, -fy * tv / z], dim=-1).reshape(-1, 2, 3)
    M = J @ R
    cov = M @ cov3d @ M.transpose(1, 2)
    cov2d = torch.stack([cov[:, 0, 0] + LOW_PASS, cov[:, 0, 1], cov[:, 1, 1] + LOW_PASS], dim=-1)
    return means2d, cov2d, pc[:, 2]


def render(splats: dict, K: torch.Tensor, R: torch.Tensor, t: torch.Tensor, W: int, H: int, sh_degree: int,
           bg: torch.Tensor, near: float = 10.0) -> dict:
    """Render a W x H view. Returns image (H, W, 3), alpha (H, W), and per-Gaussian means2d, cov2d, visible."""
    cov3d = covariance3d(splats["quats"], splats["scales"])
    means2d, cov2d, depth = project(splats["means"], cov3d, K, R, t, W, H, near)
    campos = -R.T @ t
    dirs = F.normalize(splats["means"] - campos, dim=-1)
    n_coef = (sh_degree + 1) ** 2
    sh = torch.cat([splats["sh0"], splats["shN"][:, :n_coef - 1]], dim=1)
    colors = (eval_sh(sh_degree, sh, dirs) + 0.5).clamp_min(0.0)
    image, alpha, visible = rasterize(means2d, cov2d, colors, torch.sigmoid(splats["opacities"]), depth, W, H, bg,
                                      visible=depth > near)
    return {"image": image, "alpha": alpha, "means2d": means2d, "cov2d": cov2d, "visible": visible}


def init_from_points(xyz: np.ndarray, rgb: np.ndarray, opacity: float = 0.1, sh_degree: int = 3) -> dict:
    """Isotropic Gaussians at the points, sized by the mean distance to their 3 nearest neighbours."""
    pts = torch.as_tensor(xyz, dtype=torch.float32)
    d2 = torch.cat([torch.cdist(pts[i:i + 4096], pts).topk(4, largest=False).values[:, 1:]
                    for i in range(0, len(pts), 4096)])
    scale = (d2 ** 2).mean(1).sqrt().clamp_min(1e-3)
    n = len(pts)
    quats = torch.zeros(n, 4)
    quats[:, 0] = 1.0
    return {
        "means": pts,
        "quats": quats,
        "scales": torch.log(scale)[:, None].repeat(1, 3),
        "opacities": torch.logit(torch.full((n,), opacity)),
        "sh0": rgb_to_sh0(torch.as_tensor(rgb, dtype=torch.float32) / 255.0)[:, None, :],
        "shN": torch.zeros(n, (sh_degree + 1) ** 2 - 1, 3),
    }


def save_ply(path: str | Path, splats: dict) -> None:
    """Write the scene in the .ply layout of the 3DGS reference code (readable by common splat viewers).

    f_rest_* are channel-major (all coefficients of red, then green, then blue), opacity is a logit,
    scale_* are logs, rot_* is (w, x, y, z). Units are those of the scene (mm here).
    """
    s = {k: v.detach().float().cpu().numpy() for k, v in splats.items()}
    n, n_rest = len(s["means"]), s["shN"].shape[1]
    cols = {"x": s["means"][:, 0], "y": s["means"][:, 1], "z": s["means"][:, 2],
            "nx": np.zeros(n), "ny": np.zeros(n), "nz": np.zeros(n)}
    cols.update({f"f_dc_{c}": s["sh0"][:, 0, c] for c in range(3)})
    rest = s["shN"].transpose(0, 2, 1).reshape(n, -1)
    cols.update({f"f_rest_{i}": rest[:, i] for i in range(3 * n_rest)})
    cols["opacity"] = s["opacities"]
    cols.update({f"scale_{i}": s["scales"][:, i] for i in range(3)})
    cols.update({f"rot_{i}": s["quats"][:, i] for i in range(4)})
    v = np.empty(n, dtype=[(k, "f4") for k in cols])
    for k, c in cols.items():
        v[k] = c
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    PlyData([PlyElement.describe(v, "vertex")]).write(str(path))


def load_ply(path: str | Path) -> dict:
    """Inverse of save_ply (CPU float32 tensors)."""
    v = PlyData.read(str(path))["vertex"].data
    names = v.dtype.names
    n_rest = sum(k.startswith("f_rest_") for k in names) // 3
    col = lambda *ks: np.column_stack([v[k] for k in ks]).astype(np.float32)  # noqa: E731
    rest = col(*(f"f_rest_{i}" for i in range(3 * n_rest))) if n_rest else np.zeros((len(v), 0), np.float32)
    out = {
        "means": col("x", "y", "z"),
        "quats": col("rot_0", "rot_1", "rot_2", "rot_3"),
        "scales": col("scale_0", "scale_1", "scale_2"),
        "opacities": np.asarray(v["opacity"], np.float32),
        "sh0": col("f_dc_0", "f_dc_1", "f_dc_2")[:, None, :],
        "shN": rest.reshape(len(v), 3, n_rest).transpose(0, 2, 1),
    }
    return {k: torch.from_numpy(np.ascontiguousarray(a)) for k, a in out.items()}


def sh_degree_of(splats: dict) -> int:
    return round((splats["shN"].shape[1] + 1) ** 0.5) - 1
