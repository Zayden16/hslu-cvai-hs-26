"""End to end on rendered images: make_targets -> calibrate -> estimate_poses."""
import json

import cv2
import numpy as np
import pytest

from pgm import calibrate, estimate_poses, make_targets
from pgm.camera import camera_center, load_cameras, rotation_angle_deg
from pgm.targets import MM_PER_INCH, CharucoSpec, MarkerMat, mat_to_page_mm, render_charuco_page, render_mat_page
from synth import DIST, K, PlaneRenderer, look_at, random_board_views

DPI = 200
BOARD_SCREEN = (3024, 1964, 302.1)  # laptop
MAT_SCREEN = (2360, 1640, 247.6)  # tablet


@pytest.mark.parametrize("medium", ["print", "screen"])
def test_calibrate_then_estimate_poses(tmp_path, medium):
    rng = np.random.default_rng(7)
    targets = tmp_path / "targets"
    if medium == "print":
        make_targets.main(["--out", str(targets), "--dpi", str(DPI)])
        board_json, mat_json = targets / "charuco_board.json", targets / "marker_mat.json"
        board_ppm = mat_ppm = DPI / MM_PER_INCH
        cam_dist = 560
    else:
        make_targets.main(["--out", str(targets), "--board-screen", *map(str, BOARD_SCREEN),
                           "--mat-screen", *map(str, MAT_SCREEN)])
        board_json, mat_json = targets / "charuco_screen.json", targets / "marker_mat_screen.json"
        board_ppm, mat_ppm = BOARD_SCREEN[0] / BOARD_SCREEN[2], MAT_SCREEN[0] / MAT_SCREEN[2]
        cam_dist = 320
    spec = CharucoSpec.load(board_json)
    mat = MarkerMat.load(mat_json)
    renderer = PlaneRenderer()

    # Calibration photos: board frame = world frame.
    page = render_charuco_page(spec, board_ppm, caption=False)
    ox, oy = spec.origin_mm
    calib_dir = tmp_path / "calib"
    calib_dir.mkdir()
    bw, bh = spec.squares_x * spec.square_mm, spec.squares_y * spec.square_mm
    for i, (R, t) in enumerate(random_board_views(12, bw, bh, rng)):
        img = renderer.render(page, board_ppm, lambda x, y: (ox + x, oy + y), R, t, rng)
        cv2.imwrite(str(calib_dir / f"c{i:02d}.png"), img)
    calib_json = tmp_path / "calib.json"
    calibrate.main([str(calib_dir), "--board", str(board_json), "--out", str(calib_json)])
    calib = json.loads(calib_json.read_text())
    np.testing.assert_allclose(calib["K"], K, rtol=5e-3, atol=2.0)
    np.testing.assert_allclose(calib["dist"][:2], DIST[:2], atol=0.02)
    assert calib["rms_px"] < 0.3

    # Dataset photos: two height rings around the mat.
    page = render_mat_page(mat, mat_ppm, caption=False)
    (tmp_path / "ds" / "images").mkdir(parents=True)
    truth = {}
    for elev in (30, 55):
        for az in range(0, 360, 60):
            a, e = np.radians(az + elev), np.radians(elev)
            C = cam_dist * np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
            R, t = look_at(C, [0, 0, 0], [0, 0, 1])
            name = f"e{elev}_a{az:03d}.png"
            img = renderer.render(page, mat_ppm, lambda x, y: mat_to_page_mm(mat, x, y), R, t, rng)
            cv2.imwrite(str(tmp_path / "ds" / "images" / name), img)
            truth[f"images/{name}"] = (R, t)
    estimate_poses.main([str(tmp_path / "ds"), "--calib", str(calib_json), "--mat", str(mat_json)])

    cams = load_cameras(tmp_path / "ds" / "cameras.json")
    assert (cams["W"], cams["H"]) == (1280, 960)
    assert sorted(f["file"] for f in cams["frames"]) == sorted(truth)
    for f in cams["frames"]:
        R, t = truth[f["file"]]
        assert rotation_angle_deg(R, f["R"]) < 0.2, f["file"]
        assert np.linalg.norm(camera_center(f["R"], f["t"]) - camera_center(R, t)) < 3.0, f["file"]
