"""points.ply I/O: vertex properties x, y, z (float) and red, green, blue (uchar)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement


def write_ply(path: str | Path, xyz: np.ndarray, rgb: np.ndarray | None = None) -> None:
    xyz = np.asarray(xyz, dtype=np.float32).reshape(-1, 3)
    if rgb is None:
        rgb = np.full(xyz.shape, 200, np.uint8)
    rgb = np.asarray(rgb).reshape(-1, 3)
    v = np.empty(len(xyz), dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"),
                                  ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    v["x"], v["y"], v["z"] = xyz.T
    v["red"], v["green"], v["blue"] = np.clip(rgb, 0, 255).astype(np.uint8).T
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    PlyData([PlyElement.describe(v, "vertex")]).write(str(path))


def read_ply(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """(xyz float (N,3), rgb uint8 (N,3)); rgb is grey if the file has no colour."""
    v = PlyData.read(str(path))["vertex"].data
    xyz = np.column_stack([v["x"], v["y"], v["z"]]).astype(float)
    names = v.dtype.names
    if all(c in names for c in ("red", "green", "blue")):
        rgb = np.column_stack([v["red"], v["green"], v["blue"]]).astype(np.uint8)
    else:
        rgb = np.full(xyz.shape, 200, np.uint8)
    return xyz, rgb
