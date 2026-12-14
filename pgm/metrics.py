"""Image and mask metrics: PSNR, SSIM, IoU. Own implementation (tests compare with OpenCV).

SSIM follows Wang et al. 2004: 11x11 Gaussian window with sigma 1.5, K1 = 0.01, K2 = 0.03,
borders reflected like OpenCV (BORDER_REFLECT_101). For colour images it is the mean over channels.
"""
from __future__ import annotations

import numpy as np


def psnr(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None, data_range: float = 255.0) -> float:
    """Peak signal-to-noise ratio in dB, optionally only over pixels where mask is true."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d2 = (a - b) ** 2
    if mask is not None:
        m = np.asarray(mask, bool)
        d2 = d2[m] if d2.ndim == m.ndim else d2[m, :]
    mse = d2.mean()
    return float("inf") if mse == 0 else float(10.0 * np.log10(data_range ** 2 / mse))


def gaussian_kernel(size: int = 11, sigma: float = 1.5) -> np.ndarray:
    x = np.arange(size) - (size - 1) / 2
    k = np.exp(-x * x / (2 * sigma * sigma))
    return k / k.sum()


def _filter(img: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Separable 2D filter of a single-channel image with reflect-101 borders."""
    r = len(k) // 2
    p = np.pad(img, r, mode="reflect")  # numpy 'reflect' == OpenCV BORDER_REFLECT_101
    tmp = sum(k[i] * p[:, i:i + img.shape[1]] for i in range(len(k)))
    return sum(k[i] * tmp[i:i + img.shape[0], :] for i in range(len(k)))


def ssim_map(a: np.ndarray, b: np.ndarray, data_range: float = 255.0, size: int = 11,
             sigma: float = 1.5) -> np.ndarray:
    """Per-pixel SSIM of two single-channel images."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    k = gaussian_kernel(size, sigma)
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    mu_a, mu_b = _filter(a, k), _filter(b, k)
    saa = _filter(a * a, k) - mu_a ** 2
    sbb = _filter(b * b, k) - mu_b ** 2
    sab = _filter(a * b, k) - mu_a * mu_b
    return ((2 * mu_a * mu_b + c1) * (2 * sab + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (saa + sbb + c2))


def ssim(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None, data_range: float = 255.0) -> float:
    """Mean SSIM (over channels for colour images), optionally averaged only inside mask."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch {a.shape} vs {b.shape}")
    chans = [(a, b)] if a.ndim == 2 else [(a[..., c], b[..., c]) for c in range(a.shape[2])]
    vals = []
    for x, y in chans:
        m = ssim_map(x, y, data_range)
        vals.append(m[np.asarray(mask, bool)].mean() if mask is not None else m.mean())
    return float(np.mean(vals))


def iou(a: np.ndarray, b: np.ndarray) -> float:
    """Intersection over union of two boolean masks (1.0 if both are empty)."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    union = (a | b).sum()
    return 1.0 if union == 0 else float((a & b).sum() / union)
