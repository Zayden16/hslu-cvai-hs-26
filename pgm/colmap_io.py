"""Read and write COLMAP text models (cameras.txt, images.txt, points3D.txt).

COLMAP conventions, and how they map to ours:
- images.txt stores world -> camera poses like ours, as a unit quaternion (QW QX QY QZ, Hamilton,
  scalar first) and a translation: x_cam = R(q) @ X + t.
- Pixel centres sit at +0.5 in COLMAP, at integers in OpenCV: cx_opencv = cx_colmap - 0.5.
- Each image takes two lines in images.txt: the pose line, then its 2D points (which may be empty).

Only what Part B needs is kept: intrinsics, poses, 2D observations, and 3D points with colour and error.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# COLMAP camera models we can express as OpenCV K + [k1, k2, p1, p2, k3].
MODEL_PARAMS = {
    "SIMPLE_PINHOLE": ["f", "cx", "cy"],
    "PINHOLE": ["fx", "fy", "cx", "cy"],
    "SIMPLE_RADIAL": ["f", "cx", "cy", "k1"],
    "RADIAL": ["f", "cx", "cy", "k1", "k2"],
    "OPENCV": ["fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2"],
    "FULL_OPENCV": ["fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6"],
}


@dataclass
class ColmapCamera:
    id: int
    model: str
    width: int
    height: int
    params: np.ndarray

    def opencv(self) -> tuple[np.ndarray, np.ndarray]:
        """(K, dist) in OpenCV conventions: pixel centres at integers, dist = [k1, k2, p1, p2, k3]."""
        if self.model not in MODEL_PARAMS:
            raise ValueError(f"camera model {self.model} is not supported")
        p = dict(zip(MODEL_PARAMS[self.model], self.params))
        fx = p.get("fx", p.get("f"))
        fy = p.get("fy", p.get("f"))
        if any(abs(p.get(k, 0.0)) > 0 for k in ("k4", "k5", "k6")):
            raise ValueError("FULL_OPENCV with k4..k6 != 0 (rational model) does not fit cameras.json")
        K = np.array([[fx, 0.0, p["cx"] - 0.5], [0.0, fy, p["cy"] - 0.5], [0.0, 0.0, 1.0]])
        dist = np.array([p.get(k, 0.0) for k in ("k1", "k2", "p1", "p2", "k3")], dtype=float)
        return K, dist

    @staticmethod
    def from_opencv(cam_id: int, K: np.ndarray, dist: np.ndarray, width: int, height: int) -> "ColmapCamera":
        """OPENCV model (FULL_OPENCV if k3 != 0) from OpenCV K and dist."""
        k1, k2, p1, p2, k3 = dist
        params = [K[0, 0], K[1, 1], K[0, 2] + 0.5, K[1, 2] + 0.5, k1, k2, p1, p2]
        model = "OPENCV"
        if k3 != 0:
            model, params = "FULL_OPENCV", params + [k3, 0.0, 0.0, 0.0]
        return ColmapCamera(cam_id, model, int(width), int(height), np.array(params, dtype=float))


@dataclass
class ColmapImage:
    id: int
    qvec: np.ndarray  # (qw, qx, qy, qz)
    tvec: np.ndarray
    camera_id: int
    name: str
    xys: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))  # COLMAP pixel coordinates
    point3d_ids: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))  # -1 = none

    @property
    def R(self) -> np.ndarray:
        return qvec_to_rotmat(self.qvec)


@dataclass
class ColmapPoints:
    ids: np.ndarray  # (N,)
    xyz: np.ndarray  # (N,3)
    rgb: np.ndarray  # (N,3) uint8
    error: np.ndarray  # (N,) mean reprojection error in px, as stored by COLMAP


@dataclass
class ColmapModel:
    cameras: dict[int, ColmapCamera]
    images: dict[int, ColmapImage]
    points: ColmapPoints


def qvec_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Unit quaternion (w, x, y, z) -> rotation matrix. The quaternion is normalised first."""
    w, x, y, z = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def rotmat_to_qvec(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> unit quaternion (w, x, y, z) with w >= 0 (Shepperd's method)."""
    R = np.asarray(R, dtype=float)
    tr = np.trace(R)
    if tr > 0:
        s = 2.0 * np.sqrt(tr + 1.0)
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    q /= np.linalg.norm(q)
    return -q if q[0] < 0 else q


# ---------------------------------------------------------------- reading

def _data_lines(path: Path):
    """Lines of a COLMAP text file without comments. Empty lines are kept (images.txt needs them)."""
    for line in Path(path).read_text().splitlines():
        if not line.startswith("#"):
            yield line.strip()


def read_cameras_txt(path: str | Path) -> dict[int, ColmapCamera]:
    cams = {}
    for line in _data_lines(path):
        if not line:
            continue
        e = line.split()
        cams[int(e[0])] = ColmapCamera(int(e[0]), e[1], int(e[2]), int(e[3]), np.array(e[4:], dtype=float))
    return cams


def read_images_txt(path: str | Path) -> dict[int, ColmapImage]:
    images = {}
    lines = list(_data_lines(path))
    i = 0
    while i < len(lines):
        if not lines[i]:  # stray empty line between images
            i += 1
            continue
        e = lines[i].split()
        img = ColmapImage(int(e[0]), np.array(e[1:5], dtype=float), np.array(e[5:8], dtype=float),
                          int(e[8]), " ".join(e[9:]))
        pts = lines[i + 1].split() if i + 1 < len(lines) else []
        if pts:
            a = np.array(pts, dtype=float).reshape(-1, 3)
            img.xys, img.point3d_ids = a[:, :2], a[:, 2].astype(np.int64)
        images[img.id] = img
        i += 2
    return images


def read_points3d_txt(path: str | Path) -> ColmapPoints:
    ids, xyz, rgb, err = [], [], [], []
    for line in _data_lines(path):
        if not line:
            continue
        e = line.split()
        ids.append(int(e[0]))
        xyz.append([float(v) for v in e[1:4]])
        rgb.append([int(v) for v in e[4:7]])
        err.append(float(e[7]))
    return ColmapPoints(np.array(ids, dtype=np.int64), np.array(xyz, dtype=float).reshape(-1, 3),
                        np.array(rgb, dtype=np.uint8).reshape(-1, 3), np.array(err, dtype=float))


def read_model_txt(folder: str | Path) -> ColmapModel:
    """Read cameras.txt, images.txt and points3D.txt from a sparse_txt folder."""
    folder = Path(folder)
    for name in ("cameras.txt", "images.txt"):
        if not (folder / name).exists():
            raise FileNotFoundError(f"{folder / name} not found (expected a COLMAP text model)")
    points = (read_points3d_txt(folder / "points3D.txt") if (folder / "points3D.txt").exists()
              else ColmapPoints(np.zeros(0, np.int64), np.zeros((0, 3)), np.zeros((0, 3), np.uint8), np.zeros(0)))
    return ColmapModel(read_cameras_txt(folder / "cameras.txt"), read_images_txt(folder / "images.txt"), points)


# ---------------------------------------------------------------- writing

def write_model_txt(folder: str | Path, model: ColmapModel) -> None:
    """Write a COLMAP text model. Point tracks are rebuilt from the images' point3d_ids."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)

    lines = ["# Camera list with one line of data per camera:",
             "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]"]
    for c in model.cameras.values():
        lines.append(" ".join([str(c.id), c.model, str(c.width), str(c.height)] + [f"{v:.12g}" for v in c.params]))
    (folder / "cameras.txt").write_text("\n".join(lines) + "\n")

    tracks: dict[int, list[str]] = {int(i): [] for i in model.points.ids}
    lines = ["# Image list with two lines of data per image:",
             "#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME",
             "#   POINTS2D[] as (X, Y, POINT3D_ID)"]
    for img in model.images.values():
        lines.append(" ".join([str(img.id)] + [f"{v:.17g}" for v in (*img.qvec, *img.tvec)]
                              + [str(img.camera_id), img.name]))
        lines.append(" ".join(f"{x:.6f} {y:.6f} {int(p)}" for (x, y), p in zip(img.xys, img.point3d_ids)))
        for idx, p in enumerate(img.point3d_ids):
            if p >= 0:
                tracks[int(p)].append(f"{img.id} {idx}")
    (folder / "images.txt").write_text("\n".join(lines) + "\n")

    lines = ["# 3D point list with one line of data per point:",
             "#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)"]
    p = model.points
    for i, X, c, e in zip(p.ids, p.xyz, p.rgb, p.error):
        lines.append(" ".join([str(int(i))] + [f"{v:.12g}" for v in X] + [str(int(v)) for v in c]
                              + [f"{e:.6g}"] + tracks[int(i)]))
    (folder / "points3D.txt").write_text("\n".join(lines) + "\n")
