import cv2
import numpy as np
import pytest

from pgm.camera import distort, project, rodrigues, rodrigues_inv, rotation_angle_deg, undistort
from pgm.pnp import solve_pnp
from pgm.zhang import calibrate
from synth import DIST, K, W, H, look_at, random_board_views, synthetic_calibration_data


@pytest.mark.parametrize("angle", [0.0, 1e-9, 1e-3, 0.7, 2.5, np.pi - 1e-5, np.pi])
def test_rodrigues_matches_opencv_and_roundtrips(angle):
    rng = np.random.default_rng(1)
    axis = rng.normal(size=3)
    rvec = axis / np.linalg.norm(axis) * angle
    R = rodrigues(rvec)
    np.testing.assert_allclose(R, cv2.Rodrigues(rvec)[0], atol=1e-12)
    np.testing.assert_allclose(rodrigues(rodrigues_inv(R)), R, atol=1e-9)


def test_projection_matches_opencv():
    rng = np.random.default_rng(2)
    X = rng.uniform(-200, 200, (50, 3))
    rvec, t = np.array([0.3, -0.2, 0.1]), np.array([10.0, -5.0, 600.0])
    dist = np.array([-0.2, 0.1, 0.001, -0.002, 0.03])
    ref = cv2.projectPoints(X, rvec, t, K, dist)[0].reshape(-1, 2)
    np.testing.assert_allclose(project(X, rodrigues(rvec), t, K, dist), ref, atol=1e-9)


def test_undistort_inverts_distort_across_the_image():
    u, v = np.meshgrid(np.linspace(0, W - 1, 20), np.linspace(0, H - 1, 15))
    xd = (np.column_stack([u.ravel(), v.ravel()]) - K[:2, 2]) / np.diag(K)[:2]
    np.testing.assert_allclose(distort(undistort(xd, DIST), DIST), xd, atol=1e-10)


def test_zhang_recovers_intrinsics_from_noisy_views():
    rng = np.random.default_rng(3)
    obj, img, poses = synthetic_calibration_data(12, rng, noise_px=0.2)
    res = calibrate(obj, img, (W, H))
    est = dict(zip(["fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2"], [*res.K[[0, 1, 0, 1], [0, 1, 2, 2]], *res.dist]))
    true = dict(zip(est, [*K[[0, 1, 0, 1], [0, 1, 2, 2]], *DIST]))
    for name in est:  # truth within 3 reported standard deviations
        assert abs(est[name] - true[name]) < 3 * res.std[name], name
    assert abs(res.rms - 0.2 * np.sqrt(2)) < 0.03  # 2D error of 0.2 px per axis noise

    # Same objective as OpenCV, so the same optimum.
    _, K_cv, d_cv, _, _ = cv2.calibrateCamera([o.astype(np.float32) for o in obj],
                                              [u.astype(np.float32) for u in img], (W, H), None, None,
                                              flags=cv2.CALIB_FIX_K3)
    np.testing.assert_allclose(res.K, K_cv, atol=1e-2)
    np.testing.assert_allclose(res.dist, d_cv.ravel()[:5], atol=1e-4)
    for (R, t), rv, tv in zip(poses, res.rvecs, res.tvecs):
        assert rotation_angle_deg(R, rodrigues(rv)) < 0.3
        assert np.linalg.norm(tv - t) < 2.0


def test_zhang_closed_form_is_exact_without_noise_or_distortion():
    rng = np.random.default_rng(4)
    gx, gy = np.meshgrid(np.arange(1, 9) * 28.0, np.arange(1, 6) * 28.0)
    board = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)])
    poses = random_board_views(5, 252.0, 168.0, rng)
    img = [project(board, R, t, K, np.zeros(5)) for R, t in poses]
    res = calibrate([board] * 5, img, (W, H))
    np.testing.assert_allclose(res.K_init, K, rtol=1e-6)


def _mat_points():
    """8 markers (40 mm) on a 110 mm ring: corners, image points and marker ids."""
    h = 20.0
    offs = np.array([[-h, h], [h, h], [h, -h], [-h, -h]])
    X, ids = [], []
    for k in range(8):
        a = 2 * np.pi * k / 8
        c = 110.0 * np.array([np.cos(a), np.sin(a)])
        X.append(np.column_stack([c + offs, np.zeros(4)]))
        ids += [100 + k] * 4
    return np.vstack(X), np.array(ids)


def test_pnp_planar_rejects_misplaced_marker():
    rng = np.random.default_rng(5)
    X, ids = _mat_points()
    R, t = look_at([300.0, -250.0, 350.0], [0, 0, 0], [0, 0, 1])
    uv = project(X, R, t, K, DIST) + rng.normal(0, 0.3, (len(X), 2))
    uv[ids == 103] += 40.0  # e.g. a misidentified marker
    res = solve_pnp(X, uv, K, DIST, groups=ids)
    assert not res.inliers[ids == 103].any() and res.inliers[ids != 103].all()
    assert rotation_angle_deg(R, res.R) < 0.1
    assert np.linalg.norm(-res.R.T @ res.t - (-R.T @ t)) < 1.0
    assert res.rms < 0.5


def test_pnp_non_planar():
    rng = np.random.default_rng(6)
    X = rng.uniform(-100, 100, (30, 3))
    R, t = look_at([400.0, 300.0, 250.0], [0, 0, 0], [0, 0, 1])
    uv = project(X, R, t, K, DIST) + rng.normal(0, 0.3, (len(X), 2))
    res = solve_pnp(X, uv, K, DIST)
    assert res.inliers.all()
    assert rotation_angle_deg(R, res.R) < 0.1
    assert np.linalg.norm(-res.R.T @ res.t - (-R.T @ t)) < 1.0
