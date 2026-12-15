# Handoff to Person C (Part B → Part C)

What the Gaussian splat trainer gets from Part B, the conventions it has to respect, and how its results will be evaluated. The Part A → B handover is in [HANDOVER.md](HANDOVER.md).

## Status (2026-12-13)

| Part | State |
|---|---|
| COLMAP → `cameras.json`, alignment to our metric frame | done, tested |
| Masks (GrabCut seeded from the geometry, two passes) | done, tested on synthetic photos only |
| Visual hull → `points.ply` | done, tested |
| Evaluation: train/test split, PSNR/SSIM, pose error | done, tested; needs your renders |
| **Real dataset (`data/bread`)** | processed 2026-12-15 (see `journal.md`): 57/57 posed, hull IoU vs. masks median 0.969 |
| **Part C: our splat trainer** | done 2026-12-15 (`pgm/train_splats.py`, README "Person C workflow"): masked, test PSNR 29.4 dB / SSIM 0.887 inside the mask |
| Reference "COLMAP + gsplat" | done 2026-12-15 (`pgm/gsplat_reference.py`, `modal run modal_app.py --method gsplat`): 29.5 dB / 0.893 inside the mask, same settings as ours |

All tools were built and checked on a synthetic copy of the real scene. That dataset has the same file layout, plus the ground truth in `truth/` (details in `journal.md`, 2026-12-13). Once the real data is processed, B sends a zip with the files below. The formats won't change, so you can start on the synthetic set now.

```bash
python -m pgm.make_synthetic data/synth                      # 57 photos, 1512x2016, ~6 min
python -m pgm.colmap_to_cameras data/synth                   # -> cameras_colmap.json, points_colmap.ply
python -m pgm.masks data/synth --cameras data/synth/cameras_colmap.json
python -m pgm.carve data/synth --cameras data/synth/cameras_colmap.json
python -m pgm.masks data/synth --cameras data/synth/cameras_colmap.json --hull data/synth/points.ply
python -m pgm.carve data/synth --cameras data/synth/cameras_colmap.json --truth data/synth/truth/shape.json
python -m pgm.evaluate split data/synth                      # -> split.json
```

## What you get (per dataset folder)

| File | Content | Use |
|---|---|---|
| `images/*.jpg` | Photos. Real: 3024×4032; synthetic: 1512×2016. **Not undistorted.** | training targets |
| `cameras_colmap.json` | All photos (57/57), COLMAP's poses in our frame (mm, Z up), COLMAP's K and dist | **train with this** |
| `cameras.json` | Our marker poses, only 38/57 on the real data | only if the team wants a fully "own poses" run |
| `points.ply` | Visual hull surface: ~14 k points on a 1 mm grid, xyz in mm, rgb from the photos. Object only. | initialisation |
| `points_colmap.ply` | COLMAP's sparse points in the same frame: object, iPad and tyre (~3.7 k on synthetic) | optional extra init for the background |
| `masks/*.png` | 255 = object, 0 = background, same stem as the photo | masked loss, masked PSNR |
| `split.json` | `train` / `test` photo lists | **never train on `test`** |

## Conventions your rasteriser must match

1. **Poses** map world → camera, OpenCV style: `x_cam = R @ X + t`. The camera looks along +z, image x points right, image y points down. The camera centre is `C = -R.T @ t`.
   ```python
   import numpy as np
   from pgm.camera import load_cameras
   from pgm.ply import read_ply

   cams = load_cameras("data/bread/cameras_colmap.json")  # K (3x3), dist (5,), W, H, frames[i]["R"/"t"/"file"]
   xyz, rgb = read_ply("data/bread/points.ply")             # float mm, uint8
   for f in cams["frames"]:
       c2w = np.eye(4)
       c2w[:3, :3], c2w[:3, 3] = f["R"].T, -f["R"].T @ f["t"]    # camera -> world, OpenCV axes
       c2w_gl = c2w @ np.diag([1, -1, -1, 1])                    # OpenGL/NeRF axes (y up, looking along -z)
   ```
2. **Pixels:** integer coordinates are pixel centres (OpenCV).
   - If your rasteriser samples pixel (i, j) at (i + 0.5, j + 0.5), add 0.5 to cx and cy.
   - Use the full K (fx ≠ fy, principal point off-centre), not only a field of view: our own calibration has cy 18 px off the image centre. COLMAP's principal point is at the centre.
3. **Lens distortion:** `dist = [k1, k2, p1, p2, k3]`, and the photos still contain it. A pinhole rasteriser will be off by tens of pixels near the corners. Undistort once before training, then use `dist = 0`:
   ```python
   import cv2
   K, d, W, H = cams["K"], cams["dist"], cams["W"], cams["H"]
   mx, my = cv2.initUndistortRectifyMap(K, d, None, K, (W, H), cv2.CV_32FC1)
   und = cv2.remap(img, mx, my, cv2.INTER_LINEAR)         # masks: cv2.INTER_NEAREST
   ```
   - Do the same for the masks.
   - For the evaluation, put the undistorted test photos and masks in their own dataset folder (same file names) and evaluate against that folder. Then renders and photos use the same camera model.
4. **Units are millimetres.**
   - The cameras are ~280 mm from the origin, and the object fits in X, Y ∈ [−70, 70], Z ∈ [0, 90].
   - 3DGS defaults (position learning rate, near plane, densification thresholds) assume a scene a few units across. Either scale them with the scene extent, or divide all `t` and points by 100 for training and multiply back for export.
5. **Resolution:** to train below full size, rescale K with `pgm.estimate_poses.scale_intrinsics(K, (W, H), (w, h))`. It keeps the pixel-centre convention right; plain `K * s` shifts the principal point by up to half a pixel. Masks are resized the same way.
6. **Rotated-looking photos:** IMG_1114, 1115 and 1119 look rotated because the phone was held differently. Their poses are correct; don't rotate the images.

## Background

`points.ply` covers only the bread, but the photos also show the iPad, the tyre and the floor. **Decided (2026-12-15): masked.** Our trainer uses a random background colour outside the mask, and the reference run is scored inside the mask too. The two options were:

- **Masked:** apply the loss only inside the masks, with a fixed or random background colour. Report PSNR inside the mask (`--masks`).
- **Full image:** add `points_colmap.ply` to the initialisation so the background gets Gaussians too. Report the full-image PSNR/SSIM.

## Evaluation

- **Test photos:** `split.json` makes every 8th photo (sorted by name, starting with the first) a test photo. On the real data these are IMG_1064, 1072, 1080, 1088, 1096, 1104, 1112 and 1120, so 8 test and 49 train. They must not be used for training or densification.
- **Renders:** render each test view and save it as PNG under the photo's stem (`IMG_1064.png`). Then:
  ```bash
  python -m pgm.evaluate images renders/ data/bread --split data/bread/split.json --masks data/bread/masks --erode 2 --csv eval.csv
  ```
  Photos are resized to the render size (INTER_AREA). The output is per-image PSNR and SSIM, over the full image and inside the mask, plus their means.
- **Comparable numbers:** PSNR and SSIM inside the mask (`psnr_mask`, `ssim_mask`), with the mask shrunk by 2 px (`--erode 2`) at the render size of 756 × 1008. The edge pixels mix bread and background, so a render on a different background would be penalised there. The full-image numbers mean nothing for masked training. `pgm.train_splats` does all of this itself, against undistorted test photos (`splats/eval/gt`).
- **SSIM:** the same as in the 3DGS loss (Wang et al., 11×11 Gaussian window, σ = 1.5, K1 = 0.01, K2 = 0.03, mean over RGB). `pgm.metrics.ssim` matches `cv2.quality` to 1e-6. Using the same definition in your loss keeps the numbers comparable.
- **Reference "COLMAP + gsplat":** `modal run modal_app.py --dataset data/bread --method gsplat` (`pgm/gsplat_reference.py`).
  - It trains gsplat on the same train photos, with COLMAP's poses and sparse points, on full images (standard 3DGS, no masks).
  - It scores the test views with the same function as our trainer.
- **Poses:** `python -m pgm.evaluate poses <ref> <est>` reports rotation and camera-centre error after a similarity alignment.

## Known limitations

- **The hull cannot see concavities.** It fills the cut on top of the roll; your training should carve it back.
- **Hull colours** are averaged over frontal views, so they are slightly blurry. Fine as a starting point.
- **Metric scale:** the frame's scale comes from our marker poses. Our calibration's fx is ~2.5 % too small, so absolute sizes can be ~2 % off. Rendering is unaffected, because poses and points are consistent. The fix is in README, Person B workflow, step 1.
- **Masks** were tuned on synthetic photos. Real shadows, glare or flour may still need adjusting; `debug/masks` shows overlays.
- GPU work runs on Modal (`modal_app.py`). Our trainer is plain PyTorch, so it also runs locally on MPS or the CPU, just slower.

Questions → Person B (Philip).
