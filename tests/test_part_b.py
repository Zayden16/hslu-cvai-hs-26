"""Part B: COLMAP I/O, alignment, conversion, masks, visual hull, metrics (synthetic data only)."""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from pgm import colmap_to_cameras, evaluate
from pgm.align import Similarity, umeyama, umeyama_trimmed
from pgm.camera import camera_center, load_cameras, project, rodrigues, rotation_angle_deg, save_cameras
from pgm.carve import carve, grid_axes, grid_points, project_checked, silhouette_iou, surface_and_normals
from pgm.colmap_io import (ColmapCamera, ColmapImage, ColmapModel, ColmapPoints, qvec_to_rotmat, read_model_txt,
                           rotmat_to_qvec, write_model_txt)
from pgm.estimate_poses import scale_intrinsics
from pgm.make_synthetic import (DIST_TRUE, FULL_SIZE, K_TRUE, BreadShape, Scene, camera_dirs, fake_colmap, render,
                                ring_poses)
from pgm.masks import grabcut_mask
from pgm.metrics import iou, psnr, ssim
from pgm.targets import MarkerMat

MAT_JSON = Path(__file__).resolve().parent.parent / "targets" / "marker_mat_ipad.json"
SCALE = 0.125  # 378 x 504 renders keep the tests fast
SIZE = (round(FULL_SIZE[0] * SCALE), round(FULL_SIZE[1] * SCALE))
K_SMALL = scale_intrinsics(K_TRUE, FULL_SIZE, SIZE)


@pytest.fixture(scope="module")
def scene():
    return Scene(BreadShape(), MarkerMat.load(MAT_JSON))


@pytest.fixture(scope="module")
def views(scene):
    """12 rendered views around the bread: poses, images and true masks."""
    rng = np.random.default_rng(3)
    poses, _ = ring_poses(12, rng)
    dirs = camera_dirs(K_SMALL, DIST_TRUE, SIZE, 1)
    out = []
    for R, t in poses:
        img, mask = render(scene, dirs, R, t, SIZE, 1, rng)
        out.append((R, t, img, mask))
    return out


# ---------------------------------------------------------------- COLMAP I/O

def test_quaternion_convention_and_roundtrip():
    q = np.array([np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)])  # 90 deg about Z, scalar first
    np.testing.assert_allclose(qvec_to_rotmat(q) @ [1, 0, 0], [0, 1, 0], atol=1e-12)
    rng = np.random.default_rng(0)
    for _ in range(50):
        R = rodrigues(rng.normal(size=3) * 1.5)
        q = rotmat_to_qvec(R)
        assert q[0] >= 0 and abs(np.linalg.norm(q) - 1) < 1e-12
        np.testing.assert_allclose(qvec_to_rotmat(q), R, atol=1e-12)
    R = rodrigues([np.pi - 1e-9, 0, 0])  # near 180 deg, w ~ 0
    np.testing.assert_allclose(qvec_to_rotmat(rotmat_to_qvec(R)), R, atol=1e-9)


def test_colmap_text_roundtrip_and_opencv_intrinsics(tmp_path):
    K = np.array([[1000.0, 0, 319.5], [0, 1001.0, 239.5], [0, 0, 1]])
    dist = np.array([0.1, -0.2, 0.001, -0.002, 0.0])
    cam = ColmapCamera.from_opencv(1, K, dist, 640, 480)
    assert cam.model == "OPENCV" and cam.params[2] == 320.0 and cam.params[3] == 240.0  # +0.5 px
    K2, d2 = cam.opencv()
    np.testing.assert_allclose(K2, K)
    np.testing.assert_allclose(d2, dist)

    rng = np.random.default_rng(1)
    images = {
        7: ColmapImage(7, rotmat_to_qvec(rodrigues([0.1, 0.2, 0.3])), np.array([1.0, 2, 3]), 1, "a.jpg",
                       np.array([[10.5, 20.5], [30.0, 40.0]]), np.array([1, -1])),
        3: ColmapImage(3, rotmat_to_qvec(np.eye(3)), np.zeros(3), 1, "b.jpg"),  # no 2D points: empty line
        9: ColmapImage(9, rotmat_to_qvec(rodrigues([0.0, -0.4, 0.1])), np.array([0.5, 0, 0]), 1, "c.jpg",
                       np.array([[1.0, 2.0]]), np.array([1])),
    }
    points = ColmapPoints(np.array([1]), rng.normal(size=(1, 3)), np.array([[10, 20, 30]], np.uint8), np.array([0.7]))
    write_model_txt(tmp_path, ColmapModel({1: cam}, images, points))
    m = read_model_txt(tmp_path)
    assert sorted(m.images) == [3, 7, 9]
    assert m.images[3].name == "b.jpg" and len(m.images[3].xys) == 0
    assert m.images[9].name == "c.jpg"  # parsing did not get out of step after the empty line
    np.testing.assert_allclose(m.images[7].R, rodrigues([0.1, 0.2, 0.3]), atol=1e-12)
    np.testing.assert_allclose(m.images[7].xys, images[7].xys)
    np.testing.assert_array_equal(m.images[7].point3d_ids, [1, -1])
    np.testing.assert_allclose(m.points.xyz, points.xyz)
    assert m.points.rgb.tolist() == [[10, 20, 30]]


# ---------------------------------------------------------------- alignment

def random_similarity(rng) -> Similarity:
    return Similarity(float(rng.uniform(0.01, 300)), rodrigues(rng.normal(size=3)), rng.normal(0, 50, 3))


def test_umeyama_recovers_similarity():
    rng = np.random.default_rng(2)
    for _ in range(20):
        sim = random_similarity(rng)
        X = rng.normal(0, 100, (30, 3))
        est = umeyama(X, sim.points(X))
        assert est.s == pytest.approx(sim.s, rel=1e-9)
        np.testing.assert_allclose(est.R, sim.R, atol=1e-9)
        np.testing.assert_allclose(est.t, sim.t, atol=1e-6 * max(1.0, sim.s))
    # Inverse maps back.
    np.testing.assert_allclose(sim.inverse().points(sim.points(X)), X, atol=1e-8)


def test_umeyama_trimmed_ignores_one_outlier():
    rng = np.random.default_rng(4)
    sim = random_similarity(rng)
    X = rng.normal(0, 100, (40, 3))
    Y = sim.points(X) + rng.normal(0, 0.1, X.shape)
    Y[5] += 500.0
    est, keep = umeyama_trimmed(X, Y)
    assert not keep[5] and keep.sum() == 39
    np.testing.assert_allclose(est.R, sim.R, atol=1e-3)


def test_similarity_keeps_projections():
    """Moving points and camera by the same similarity changes no pixel: the basis of the conversion."""
    rng = np.random.default_rng(5)
    K = np.array([[800.0, 0, 320], [0, 800, 240], [0, 0, 1]])
    dist = np.array([0.05, -0.02, 0.001, 0.0005, 0.0])
    R, t = rodrigues([0.2, -0.1, 0.3]), np.array([5.0, -3.0, 40.0])
    X = rng.normal(0, 5, (50, 3))
    sim = random_similarity(rng)
    R2, t2 = sim.pose(R, t)
    np.testing.assert_allclose(project(sim.points(X), R2, t2, K, dist), project(X, R, t, K, dist), atol=1e-6)
    np.testing.assert_allclose(camera_center(R2, t2), sim.points(camera_center(R, t)[None])[0], atol=1e-6)


def test_colmap_to_cameras_end_to_end(tmp_path, scene):
    """Fake COLMAP model + noisy poses for 8 of 12 photos -> all 12 photos back in the metric frame."""
    rng = np.random.default_rng(6)
    poses, _ = ring_poses(12, rng)
    names = [f"P{i:02d}.jpg" for i in range(12)]
    model, sim = fake_colmap(scene.shape, scene, names, poses, K_SMALL, DIST_TRUE, SIZE, rng)
    write_model_txt(tmp_path / "colmap" / "sparse_txt", model)
    ours = []
    for i in rng.choice(12, 8, replace=False):
        R, t = poses[i]
        Rn = rodrigues(rng.normal(0, np.radians(0.3), 3)) @ R
        Cn = camera_center(R, t) + rng.normal(0, 1.0, 3)
        ours.append({"file": f"images/{names[i]}", "R": Rn, "t": -Rn @ Cn})
    save_cameras(tmp_path / "cameras.json", K_SMALL, DIST_TRUE, *SIZE, ours)

    colmap_to_cameras.main([str(tmp_path)])
    out = load_cameras(tmp_path / "cameras_colmap.json")
    assert len(out["frames"]) == 12
    np.testing.assert_allclose(out["K"], K_SMALL, rtol=1e-3)
    truth = dict(zip([f"images/{n}" for n in names], poses))
    for f in out["frames"]:
        R, t = truth[f["file"]]
        assert rotation_angle_deg(R, f["R"]) < 0.3, f["file"]
        assert np.linalg.norm(camera_center(R, t) - camera_center(f["R"], f["t"])) < 2.0, f["file"]
    assert (tmp_path / "points_colmap.ply").exists()


# ---------------------------------------------------------------- masks and visual hull

def test_grabcut_masks_match_truth(views, scene):
    for R, t, img, truth in views[::4]:
        mask, _ = grabcut_mask(img, K_SMALL, DIST_TRUE, R, t, [-70, 70, -70, 70, 0, 90], [15, 5, 30], scene.mat)
        assert iou(mask, truth) > 0.95


def test_visual_hull_contains_the_bread(views):
    axes = grid_axes([-70, 70, -70, 70, 0, 90], 2.0)
    P = grid_points(axes)
    vs = [({"file": f"v{i}.jpg", "R": R, "t": t}, K_SMALL, mask, None) for i, (R, t, _, mask) in enumerate(views)]
    occ, seen = carve(P, vs, SIZE, DIST_TRUE, max_miss=0)
    true = BreadShape().inside(P)
    assert (occ & true).sum() / true.sum() > 0.95  # the hull contains (almost) all of the object
    assert occ.sum() / true.sum() < 1.25  # and is not much larger (12 views, concave cut)
    surf, normals = surface_and_normals(occ.reshape([len(a) for a in axes]))
    assert surf.sum() > 0 and np.allclose(np.linalg.norm(normals, axis=1), 1.0, atol=1e-6)
    # The hull's silhouette matches every mask; a broken mask stands out.
    ious = [v for _, v in silhouette_iou(P[occ], vs, SIZE, DIST_TRUE, 2.0)]
    assert min(ious) > 0.9
    f, K, m, _ = vs[0]
    broken = m.copy()
    broken[: SIZE[1] // 2] = True  # half the image wrongly marked as object
    assert silhouette_iou(P[occ], [(f, K, broken, None)], SIZE, DIST_TRUE, 2.0)[0][1] < 0.5


def test_project_checked_rejects_fold_over():
    K = np.array([[500.0, 0, 319.5], [0, 500, 239.5], [0, 0, 1]])
    dist = np.array([0.0, -0.1, 0.0, 0.0, 0.0])  # k2 < 0 folds far points back into the image
    X = np.array([[0.0, 0.0, 10.0], [16.5, 0.0, 10.0]])  # centre, and ~59 deg off-axis (image edge ~40 deg)
    uv, ok = project_checked(X, np.eye(3), np.zeros(3), K, dist, (640, 480))
    assert ok[0] and not ok[1]
    plain = project(X, np.eye(3), np.zeros(3), K, dist)
    assert 0 <= plain[1, 0] < 640  # plain projection would have put it inside the image


# ---------------------------------------------------------------- metrics and evaluation

def test_metrics_match_opencv():
    rng = np.random.default_rng(7)
    a = cv2.GaussianBlur((rng.random((90, 120, 3)) * 255).astype(np.uint8), (0, 0), 2)
    b = np.clip(a + rng.normal(0, 6, a.shape), 0, 255).astype(np.uint8)
    assert psnr(a, b) == pytest.approx(cv2.PSNR(a, b), abs=1e-9)
    ref = np.mean(cv2.quality.QualitySSIM_compute(a, b)[0][:3])
    assert ssim(a, b) == pytest.approx(ref, abs=1e-5)
    assert ssim(a, a) == pytest.approx(1.0)
    assert psnr(a, a) == float("inf")
    m = np.zeros((4, 4), bool)
    m[:2] = True
    assert iou(m, m) == 1.0 and iou(m, ~m) == 0.0


def test_split_holds_out_every_nth_photo(tmp_path):
    (tmp_path / "images").mkdir()
    for i in range(17):
        cv2.imwrite(str(tmp_path / "images" / f"IMG_{i:04d}.jpg"), np.zeros((4, 4, 3), np.uint8))
    evaluate.main(["split", str(tmp_path), "--every", "8"])
    s = json.loads((tmp_path / "split.json").read_text())
    assert s["test"] == ["images/IMG_0000.jpg", "images/IMG_0008.jpg", "images/IMG_0016.jpg"]
    assert len(s["train"]) == 14 and not set(s["train"]) & set(s["test"])
