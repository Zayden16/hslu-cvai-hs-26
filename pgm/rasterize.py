"""Differentiable tile rasteriser for 2D Gaussians, in plain PyTorch.

Same image model as 3DGS (Kerbl et al. 2023): every pixel composites the Gaussians that cover it,
front to back,

    C = sum_i c_i a_i T_i + T_final * bg,    T_i = prod_{j<i} (1 - a_j),
    a_i = min(0.99, o_i exp(-0.5 d^T Sigma_i^-1 d)),  d = pixel - centre_i,

and a contribution with a_i < 1/255 is dropped. Autograd provides the backward pass.

How it is organised:
1. The image is cut into tiles of 16 x 16 pixels. Each Gaussian is paired with every tile its
   1/255 ellipse touches (the bounding box of the ellipse, so no contribution is lost).
2. The pairs are sorted by tile, and by depth within a tile (one stable sort by tile id of pairs
   that were generated in depth order).
3. Tiles are grouped by their number of Gaussians (powers of two). Each group becomes a dense
   (tiles, K, 256) tensor, padded to the group's largest K, so the compositing is a cumulative
   product along K. Grouping keeps padding below 2x; chunking keeps memory bounded.
"""
from __future__ import annotations

import math

import torch

ALPHA_MIN = 1.0 / 255.0
ALPHA_MAX = 0.99
TILE = 16


def _pairs(means2d, cov2d, opac, depths, visible, W, H, tile):
    """Sorted (tile, gaussian) pairs. Returns tile ids, gaussian ids (both per pair) and per-Gaussian counts."""
    ntx, nty = math.ceil(W / tile), math.ceil(H / tile)
    # Half extents of the ellipse where o * exp(-0.5 d^T S^-1 d) >= 1/255.
    k = torch.sqrt(2.0 * torch.log((opac * 255.0).clamp_min(1.0)))
    ex, ey = k * cov2d[:, 0].clamp_min(0).sqrt(), k * cov2d[:, 2].clamp_min(0).sqrt()
    tx0 = torch.floor((means2d[:, 0] - ex) / tile).long()
    tx1 = torch.floor((means2d[:, 0] + ex) / tile).long()
    ty0 = torch.floor((means2d[:, 1] - ey) / tile).long()
    ty1 = torch.floor((means2d[:, 1] + ey) / tile).long()
    ok = visible & (opac >= ALPHA_MIN) & (tx1 >= 0) & (ty1 >= 0) & (tx0 < ntx) & (ty0 < nty)
    tx0, ty0 = tx0.clamp(0, ntx - 1), ty0.clamp(0, nty - 1)
    tx1, ty1 = tx1.clamp(0, ntx - 1), ty1.clamp(0, nty - 1)
    wid = tx1 - tx0 + 1
    cnt = torch.where(ok, wid * (ty1 - ty0 + 1), torch.zeros_like(wid))

    order = torch.argsort(depths)  # pairs are generated front to back
    c = cnt[order]
    gid = torch.repeat_interleave(order, c)
    if len(gid) == 0:
        return gid, gid, cnt
    starts = torch.cumsum(c, 0) - c
    local = torch.arange(len(gid), device=gid.device) - torch.repeat_interleave(starts, c)
    w = wid[gid]
    tid = (ty0[gid] + local // w) * ntx + tx0[gid] + local % w
    tid, perm = torch.sort(tid, stable=True)
    return tid, gid[perm], cnt


def rasterize(means2d: torch.Tensor, cov2d: torch.Tensor, colors: torch.Tensor, opacities: torch.Tensor,
              depths: torch.Tensor, W: int, H: int, bg: torch.Tensor, visible: torch.Tensor | None = None,
              tile: int = TILE, budget: int = 1 << 24) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Composite N Gaussians into an H x W image.

    means2d (N, 2) px, cov2d (N, 3) as (xx, xy, yy) px^2, colors (N, C), opacities (N,) in [0, 1],
    depths (N,) for sorting, bg (C,). Pixel (i, j) is sampled at x = i, y = j.
    budget bounds the elements of one (tiles, K, pixels) tensor.

    Returns image (H, W, C), alpha = 1 - T_final (H, W), and which Gaussians touched a tile (N,).
    """
    dev, n_ch = means2d.device, colors.shape[1]
    if visible is None:
        visible = torch.ones(len(means2d), dtype=torch.bool, device=dev)
    with torch.no_grad():
        tid, gid, cnt = _pairs(means2d.detach(), cov2d.detach(), opacities.detach(), depths.detach(),
                               visible, W, H, tile)
    ntx, nty = math.ceil(W / tile), math.ceil(H / tile)
    nt, tt = ntx * nty, tile * tile

    det = (cov2d[:, 0] * cov2d[:, 2] - cov2d[:, 1] ** 2).clamp_min(1e-12)
    conic = torch.stack([cov2d[:, 2] / det, -cov2d[:, 1] / det, cov2d[:, 0] / det], dim=-1)
    off = torch.arange(tt, device=dev)
    ox, oy = (off % tile).float(), (off // tile).float()

    out_tiles, out_rgb, out_t = [], [], []
    if len(tid):
        with torch.no_grad():
            per_tile = torch.bincount(tid, minlength=nt)
            pos = torch.arange(len(tid), device=dev) - (torch.cumsum(per_tile, 0) - per_tile)[tid]
            group = torch.ceil(torch.log2(per_tile.clamp_min(1).float())).long()
            group[per_tile == 0] = -1
            pair_group = group[tid]
        for g in torch.unique(group[group >= 0]).tolist():
            with torch.no_grad():
                tiles = torch.nonzero(group == g).squeeze(1)
                kmax = int(per_tile[tiles].max())
                row = torch.full((nt,), -1, dtype=torch.long, device=dev)
                row[tiles] = torch.arange(len(tiles), device=dev)
                sel = pair_group == g
                idx = torch.zeros(len(tiles), kmax, dtype=torch.long, device=dev)
                valid = torch.zeros(len(tiles), kmax, dtype=torch.bool, device=dev)
                r, p = row[tid[sel]], pos[sel]
                idx[r, p] = gid[sel]
                valid[r, p] = True
            step = max(1, budget // (kmax * tt))
            for r0 in range(0, len(tiles), step):
                t_ids, gi, va = tiles[r0:r0 + step], idx[r0:r0 + step], valid[r0:r0 + step]
                px = ((t_ids % ntx) * tile).float()[:, None] + ox  # (n, tt)
                py = ((t_ids // ntx) * tile).float()[:, None] + oy
                mu, con = means2d[gi], conic[gi]  # (n, K, 2), (n, K, 3)
                dx = px[:, None, :] - mu[..., 0:1]
                dy = py[:, None, :] - mu[..., 1:2]
                power = -0.5 * (con[..., 0:1] * dx * dx + con[..., 2:3] * dy * dy) - con[..., 1:2] * dx * dy
                alpha = (opacities[gi][..., None] * torch.exp(power)).clamp(max=ALPHA_MAX)
                keep = va[..., None] & (power <= 0) & (alpha >= ALPHA_MIN)
                alpha = torch.where(keep, alpha, torch.zeros_like(alpha))
                log1m = torch.log1p(-alpha)
                log_t = torch.cumsum(log1m, dim=1)
                weight = alpha * torch.exp(log_t - log1m)  # alpha_i * T_i (T_i excludes i)
                out_rgb.append(torch.einsum("nkp,nkc->npc", weight, colors[gi]))
                out_t.append(torch.exp(log_t[:, -1]))
                out_tiles.append(t_ids)

    rgb = means2d.new_zeros(nt, tt, n_ch)
    trans = means2d.new_ones(nt, tt)
    if out_tiles:
        t_all = torch.cat(out_tiles)
        rgb = rgb.index_put((t_all,), torch.cat(out_rgb))
        trans = trans.index_put((t_all,), torch.cat(out_t))
    img = rgb + trans[..., None] * bg
    img = img.view(nty, ntx, tile, tile, n_ch).permute(0, 2, 1, 3, 4).reshape(nty * tile, ntx * tile, n_ch)
    alpha = (1.0 - trans).view(nty, ntx, tile, tile).permute(0, 2, 1, 3).reshape(nty * tile, ntx * tile)
    return img[:H, :W], alpha[:H, :W], cnt > 0
