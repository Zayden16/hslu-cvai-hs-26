# Project journal

Running log of milestones, decisions, problems and solutions. Newest entries at the bottom of each day.

## 2026-12-11

### Milestones
- Repo initialised (`git init`). Python 3.12 venv in `.venv` (system Python is 3.9, too old). OpenCV 5.1, NumPy 2.5, PyTorch 2.15.
- `pgm/` package for Person A, all core geometry written from scratch:
  - `camera.py`: Rodrigues, OpenCV distortion model, iterative undistortion, `cameras.json` I/O.
  - `lm.py`: Levenberg–Marquardt.
  - `homography.py`: normalized DLT and geometric refinement.
  - `zhang.py`: Zhang calibration (closed form + full refinement + parameter σ).
  - `pnp.py`: planar/DLT PnP, RANSAC over whole markers, LM refinement.
  - `targets.py`, `make_targets.py`: printable or on-screen ChArUco board and marker mat.
  - `calibrate.py`, `estimate_poses.py`, `run_colmap.py`: CLIs.
- Synthetic test suite: 15 tests, ~8 s, including end-to-end runs on rendered photos for both printed and on-screen targets. Results match `cv2.calibrateCamera` / `cv2.solvePnP` to within 0.01 px and 0.001 mm.
- First real capture session (see below).

### Decisions
- **Conventions:** world frame = marker mat, millimetres, origin at the mat centre, Z up. Poses are world → camera. Pixel convention is OpenCV's (integer = pixel centre), so `cx_colmap = cx_opencv + 0.5`.
- **Own vs. library code:** OpenCV is used only for ArUco/ChArUco detection, plus reference comparisons (`--compare-opencv`, tests).
- **Markers:** dictionary `DICT_5X5_250`. Board uses ids 0–26, mat uses 100–107, so the two never get confused.
- **Calibration model:** k3 is fixed to 0 by default. Views above 1 px RMS are dropped and the calibration is rerun.
- **No printer** → targets shown on screens.
  - Board on this MacBook: `targets/charuco_macbook.*`, 3024×1890 px so it fits below the notch in full-screen; squares 28.80 mm.
  - Mat on an iPad Pro 11" (3rd gen): `targets/marker_mat_ipad.*`, 8 markers of 20.21 mm, 91 mm free centre. An iPad board also exists: `targets/charuco_ipad.*`.
- **No camera/tripod** → handheld iPhone.
- **No turntable** (it's at work) → the object and iPad stay still and the photographer walks around them. A static background is then fine for COLMAP, so no backdrop is needed.
- **Insight:** the board's absolute size does not affect the intrinsics (planar calibration is scale invariant), so measuring the board on screen is optional. The mat marker size only sets the metric scale of the poses.

### Capture session 1 (21:09–21:17)
iPhone 17 Pro, main lens (24 mm equiv.), ProRAW DNG 48 MP, 94 photos in `~/Downloads`.

| Photos | Content | Notes |
|---|---|---|
| IMG_1064–1120 (57) | Bread roll on iPad mat, iPad lying on a car tyre | 4 photos held differently (1114: rotated 180°; 1115, 1119: landscape) |
| IMG_1121 | Ruler on the MacBook board | Telephoto (99 mm equiv.), excluded |
| IMG_1122–1157 (36) | MacBook board for calibration | 1129 held in landscape |

### Problems and solutions
- **ProRAW DNGs, 48 MP, 6.7 GB in total; our tools read JPG only.**
  Added `pgm/import_photos.py`: decodes with macOS `sips`, downsizes to 12 MP (3024×4032), writes JPG. Imported to `data/calib/` and `data/bread/images/`.
- **Mixed EXIF orientations** (phone held differently). Intrinsics belong to the sensor layout, so all photos get the same rotation (the most common tag) and the tag is dropped. Geometry is consistent; the odd photos just look rotated. This also avoids COLMAP and OpenCV disagreeing about orientation.
- **Telephoto photo in the set** → the import tool skips photos whose 35 mm-equivalent focal length differs from the majority.
- **Focus was not locked:** the Apple `FocusPosition` tag varies 108–176 in calibration and 140–255 in the dataset. Focus breathing changes the focal length slightly from photo to photo. Unresolved for this session.
- **Calibration photos blurred:** dim light, 1/33–1/40 s, ISO 250–500, handheld.
  - ArUco detection fails on half of them: 18/36 usable.
  - 12 of those exceed 1 px RMS → only **6 views** kept. RMS 0.84 px, corner coverage 43%.
  - fx = 2863 px (EXIF-based estimate ≈ 2795 px); k1 = 0.20, k2 = −0.50, both poorly constrained.
- **Poses: only 20/57 photos posed** at the 3 px RANSAC threshold.
  - Diagnosis in progress: after a loose PnP fit, the per-marker reprojection errors are 2–8 px at 12 MP (markers are 160–350 px wide).
  - Suspected causes: weak calibration (few blurry views, distortion poorly constrained), focus breathing, glare on the iPad.

### Pose diagnosis (continued)
- **Free homography test:** an 8-DoF plane→image fit, which absorbs any intrinsics error, still leaves 2–9 px RMS per photo (max 30 px). So the problem is mostly in the detections, not only the calibration.
- **Causes found:**
  - The bread roll (~10 cm) is larger than the 9 cm free centre. It covers markers, and partly covered markers are still detected with wrong corners (up to 25 px off).
  - Lamp glare on the iPad.
  - Motion blur.
- **Corner refinement compared** (median homography residual): none 2.16 px, subpix 2.41 px (current), apriltag 2.93 px, contour 4.51 px. No method fixes it; this is the noise floor of these photos (~2 px at 12 MP).
- **RANSAC threshold:** 3 px is too tight for blurry 12 MP photos. 5 px → 40/57 posed (median 2.3 px); 8 px → 44/57 (median 3.1 px).
- **Self-calibration from the mat views** (53 views): RMS 4.3 px. Unusable because of the same outliers.
- `run_colmap.py` fix: COLMAP 4.2 prints `-h` to stderr, so option detection now reads both streams. COLMAP 4.2.1 (CPU only, installed) is running on `data/bread`.

### COLMAP reference + handover
- **COLMAP 4.2.1 (Homebrew, CPU only):** 11.5 min for 57 photos (extraction 5 min, brute-force matching 6 min). **57/57 registered** in one model; fx 2937 (ours 2863, −2.5%).
- **Fixes to `run_colmap.py`:**
  - The default CPU matcher crashes in faiss (`inverted_list_context` assertion) → use `--SiftMatching.cpu_brute_force_matcher 1`.
  - CPU mode is now automatic when COLMAP has no GPU support.
  - It now converts the largest model, not `sparse/0` (here `0` had 2 images and `1` had 57).
- **Final MVP poses:** `estimate_poses --thresh-px 5 --max-rms 3` → 38/57 posed, median 2.28 px.
- **Ours vs. COLMAP** (similarity-aligned on 38 photos): median 0.92° / 3.3 mm, worst 4.9° / 17.5 mm, at ~270 mm distance.
- **Decision:** hand iteration 1 to Philip (Person B) for the weekend as-is: `HANDOVER.md` plus a data zip. COLMAP → `cameras.json` conversion and alignment stay with Part B. All 57 frames in the metric frame will come from that.

### Open / next
- Retake: object smaller than 9 cm (or a bigger mat), lamp out of the iPad's reflection, AE/AF lock, faster shutter / more light, steadier calibration photos taken last.
- Consider resolution-aware defaults for `--thresh-px` / `--max-rms` (3 px is too tight at 12 MP).
- Person C needs a CUDA GPU for training (e.g. vast.ai); this Mac has none.

## 2026-12-13 (Part B, Philip)

### Milestones
- Branch `person-b`. The handover zip isn't on this machine yet, so all Part B tools were built and checked on a synthetic dataset with the same layout as `data/bread`.
- **`pgm/make_synthetic.py`:** sphere-traced renderer of the real scene.
  - Scene: bumpy bread roll (102 × 86 × 60 mm) with a cut on top, larger than the free centre; the iPad screen showing `marker_mat_ipad`; a dark tyre and a brown floor; lamp shadow and glare.
  - Cameras: 57 on 3 rings at ~280 mm; 3 photos held rotated; camera shake on ~1/3 of the photos.
  - Writes:
    - `calib.json`, deliberately off: fx −2.5 %, cy +18 px, k1/k2 off.
    - `cameras.json`, from `estimate_poses` run on the renders.
    - A COLMAP-style text model in a random similarity frame.
    - `truth/`: true poses, masks and shape.
- **New modules:**
  - `colmap_io.py`: COLMAP text I/O and quaternions.
  - `align.py`: Umeyama, with one trimming pass.
  - `colmap_to_cameras.py`: converter with a reprojection self-check.
  - `show_cameras.py`: frustums.
  - `masks.py`: GrabCut seeded from the geometry.
  - `carve.py`: visual hull → `points.ply`.
  - `metrics.py`: PSNR/SSIM/IoU.
  - `evaluate.py`: poses, masks, split, images.
- `tests/test_part_b.py`: 11 tests. The whole suite is 26 tests in ~12 s.
- `HANDOFF.md` for Person C:
  - Inputs: `cameras_colmap.json`, `points.ply`, `masks/`, `split.json`.
  - Conventions: OpenCV poses, integer pixel centres, photos still distorted, millimetres.
  - The evaluation protocol.

### Results on data/synth (57 photos, 1512×2016)
- **Our marker poses:** 52/57 posed. The 5 failures are shaken photos.
- **Ours vs. COLMAP after alignment:** median 0.43° / 1.4 mm, worst 5.5° / 24 mm. The real set had median 0.92° / 3.3 mm, worst 4.9° / 17.5 mm.
- **Converter self-check:** COLMAP's observations reprojected with the converted cameras give 1.28 px, against 1.43 px stored by COLMAP. So the conventions are right: quaternion `qw` first, +0.5 px, the scale applied to t.
- **Converted COLMAP poses vs. truth:** 0.10°, but **6.2 mm** in camera position. The error is a scale error: the metric frame comes from our marker poses, and our fx is 2.5 % too small, so our cameras sit ~2 % too close.
  - Rerunning `estimate_poses` with COLMAP's intrinsics (`colmap_to_cameras --calib-out`) and aligning again gives **0.13° / 0.5 mm**.
- **Masks:**
  - Pass 1: median IoU 0.996, but 2 of 57 masks failed (0.36, 0.45). The dark tyre behind the bread lay inside the projected box.
  - The first hull flagged exactly those two masks (silhouette IoU 0.36 / 0.46).
  - Pass 2, restricted to the hull's silhouette + 2 %: min 0.979, median 0.996.
- **Visual hull (1 mm voxels, max 2 misses), against the true shape:**

  | Inputs | IoU | Object kept |
  |---|---|---|
  | Perfect (true poses and masks) | 0.993 | 99.7 % |
  | Our pipeline, with the COLMAP-K rescale | 0.974 | 99.8 % |
  | Our pipeline, without it | 0.943 | 94.7 % |

  The gap without the rescale is the ~2 % scale error.
- **Own SSIM** matches `cv2.quality.QualitySSIM` to 1e-6; PSNR matches `cv2.PSNR` exactly.

### Problems and solutions
- **First renders eroded the silhouettes by ~1 mm.** The sphere tracer gave up on grazing rays after 150 steps, so the true masks were ~3 % too small and a perfect hull kept only 90 % of the object. Now: 600 steps, and near-hits at the end count as hits.
- **Space carving with distortion:** `k2 < 0` folds points far outside the field of view back into the image. `carve.project_checked` rejects points beyond the image's undistorted radius before applying distortion. This matters for our real calibration (k2 = −0.50).
- **`--max-miss`:** with few views (9), a tolerance of 2 inflates the hull by ~14 %. With 57 views it costs little and absorbs single bad masks. Default 2.

### Open / next
- Run everything on `data/bread` as soon as the zip is here; tune the masks on the real photos (shadows, glare, flour).
- Recommend to Person A: compute the marker poses with COLMAP's intrinsics (or a better calibration) before aligning. This fixes the metric scale.
- With Person C: agree on `split.json` (every 8th photo is a test photo) before training. `points.ply` is in mm.

## 2026-12-15 (Part B on the real data, Person A)

### Milestones
- Pulled `person-b` (merged into `main` as PR #1). All 26 tests pass (~10 s).
- Ran the full Person B workflow from the README on `data/bread`, the real capture, with no code changes. Runtime ~2 min.

### Results on data/bread (57 photos, 3024×4032)
- **Converter:** 57/57 photos in our frame. Aligned on 35 of 38 shared photos; IMG_1081, 1083 and 1116 were dropped as outliers. Ours vs. COLMAP: rotation median 0.89°, centre median 3.0 mm.
- **Self-check:** reprojecting COLMAP's observations with the converted cameras gives a mean of 0.89 px, against COLMAP's own 0.76 px, so the conventions hold on real data too.
- **Scale fix:** the marker poses were recomputed with COLMAP's intrinsics (`cameras_kcolmap.json`, fx 2937 instead of 2863), and `cameras_colmap.json` was aligned to them.
- **Masks:** both passes ran; checked visually on all 57 overlays (`debug/realB/masks2`). The tyre and the iPad's edge stay outside the masks.
- **Visual hull:** 143 cm³, 67 × 82 × 47 mm. `points.ply` has 10,373 surface points. Silhouette vs. mask IoU: median 0.969, min 0.895.
- **split.json:** 49 train and 8 test photos, the ones listed in HANDOFF.md.

### Problems
- **IMG_1106 (IoU 0.895):** the mask leaves out the light crumb where the bite was taken, because GrabCut confuses it with the white screen. The hull is barely affected (`--max-miss 2` and the other views cover it). It matters for a masked loss on that photo. Fix later: a colour model for the crumb, or drop that photo from the masked loss.

### Open / next
- ~~Zip `data/bread` for Person C~~: not needed, we do Part C ourselves (next entry).

## 2026-12-15 (Part C, Person A + C)

### Milestones
- **Own Gaussian splat trainer, plain PyTorch:**
  - `pgm/splats.py`: parameters, SH up to degree 3, EWA projection.
  - `pgm/rasterize.py`: tile rasteriser.
  - `pgm/train_splats.py`: training, densify/prune, test renders and scores.
  - `pgm/export_splats.py`: turntable video, WebGL2 viewer.
- **GPU runs on Modal** (`modal_app.py`, workspace dspro1, volume `pgm-data`): uploads only changed inputs, trains on an L4, renders the video, downloads `splats/`.
- `tests/test_part_c.py`, 4 tests:
  - a rendered Gaussian lands where `pgm.camera.project` puts its centre;
  - the EWA covariance matches 400 k projected samples (< 1.5 %);
  - the tile rasteriser equals brute-force compositing, image and gradients;
  - end to end on a synthetic sphere: about 33 dB on held-out views.
  - The whole suite is 30 tests in ~16 s.
- **First real run on data/bread:** 7000 steps at 756 × 1008, cropped to the mask; 10,373 → 25,189 Gaussians; 14.4 min on an L4 (8–11 it/s; MPS on the M6 does 6.5 it/s).

  | Test photo | PSNR (mask) | SSIM (mask) |
  |---|---|---|
  | IMG_1064 | 32.45 | 0.912 |
  | IMG_1072 | 32.96 | 0.926 |
  | IMG_1080 | 29.40 | 0.912 |
  | IMG_1088 | 30.47 | 0.916 |
  | IMG_1096 | 29.57 | 0.898 |
  | IMG_1104 | 21.51 | 0.716 |
  | IMG_1112 | 33.66 | 0.940 |
  | IMG_1120 | 24.86 | 0.875 |
  | **mean** | **29.36** | **0.887** |

### Decisions
- **Masked training.** HANDOFF left masked vs. full image open; we chose masked. The hull only covers the bread, and the background (tyre, floor, room) is not what we want to reconstruct.
  - A random background colour every step forces transparency outside the mask.
  - Scores are inside the mask, shrunk by 2 px. Without the erosion, the edge pixels (bread blended with the photo's background vs. our white) cost several dB: 25.6 vs. 33 dB on the synthetic test.
  - Added `--erode` and `ssim_mask` to `pgm.evaluate images`.
- **Crop to the mask** with a 10 % margin and shift the principal point. The bread covers only 3–8 % of a photo, so this saves ~90 % of the pixels per step.
- **Rasteriser without custom CUDA:** pairs (tile, Gaussian) are sorted, and tiles are grouped by Gaussian count into padded tensors (powers of two), so compositing is a cumprod and autograd does the backward pass. Grouping keeps padding below 2×.
- **Densification gradient in NDC units of a full-frame loss** (the crop's mean loss is rescaled by crop area / frame area). That way 3DGS's threshold of 2e-4 keeps its meaning.
- **3DGS's screen-size pruning is not used.** In the reference code it compares against statistics that were just reset, so it never fires.

### Problems
- **IMG_1104 (21.5 dB) and IMG_1120 (24.9 dB):** inside the mask both photos are darker than the render: 15 % and 10 %. The other test photos are within ±8 %. Exposure was not locked, and the model learns the average brightness. Visible in `debug/partC/test_views.jpg`. Fix in the capture (AE lock), or later per-photo exposure compensation in training.
- **Modal image build** takes ~3 min the first time (torch + CUDA wheels), then it is cached.

### Reference "COLMAP + gsplat" (same day)
- `pgm/gsplat_reference.py`, method `gsplat` in `modal_app.py`.
  - The standard 3DGS recipe on gsplat 1.5.3: `rasterization()` + `DefaultStrategy` with simple_trainer's learning rates.
  - Inputs: COLMAP's poses and sparse points (`points_colmap.ply`, bread and background), the full undistorted photos, no masks.
  - Scored with the same function as ours (`train_splats.score_test_views`), so the masks, erosion, resolution and test photos are identical.
- **Same settings as our run 1** (0.25 scale, 7000 steps, densify until 3500, L4):

  | | Ours | gsplat |
  |---|---|---|
  | PSNR (mask) | 29.36 dB | 29.48 dB |
  | SSIM (mask) | 0.887 | 0.893 |
  | Gaussians | 25,189 (bread only) | 211,818 (whole scene) |
  | Training time | 14.4 min | 2.1 min |

  - Our trainer is within 0.12 dB of gsplat. Per photo, the difference is ±1.3 dB either way.
  - gsplat is about 7× faster (CUDA kernels vs. our plain PyTorch rasteriser) and also models the background.
  - gsplat scores the same low values on IMG_1104 (21.2 dB) and IMG_1120 (24.9 dB). That confirms these two are a capture problem (exposure), not a trainer problem.
- **Image build problems on Modal:**
  - gsplat's prebuilt wheels exist only for Python 3.10, which Modal 1.7 no longer supports.
  - Instead it is compiled from source on `nvidia/cuda:12.4.1-devel` with torch 2.4.1. That build needs `setuptools`/`wheel` (no build isolation) and `clang`.
  - The first build takes about 8 minutes, then it is cached.

- **The high-resolution runs were lost twice** (at step 14,000 / 12,500, then after 3 min). Each time the local `modal run` client was killed: here by the coding agent's job time limit, but a sleeping laptop or a network drop would do the same.
  - A function called with `.remote()` from the local entrypoint is cancelled together with its client, even with `--detach`.
  - Fix: `modal_app.py` now starts the job with `.spawn()`. With `modal run --detach`, the job survives the client; checked by killing the client, after which both jobs kept training.
  - The new `--fetch` mode downloads a finished run.
- **At run-1 settings, gsplat has about as many Gaussians on the bread as we do:** 31.9 k vs. 25.2 k inside the bread's box. The other 180 k model the background. So our densification is not lagging.

- **gsplat at 0.5 scale / 30 k steps (H100, 7.9 min):** 29.13 dB / SSIM 0.864 inside the mask, 416 k Gaussians. Sharper than at 0.25 (individual oat flakes), but the scores are lower, because at twice the resolution there is more fine detail and noise to match. Scores are only comparable at the same resolution.
- **The web viewer showed a single colour for the gsplat model.** Three causes, all fixed in `export_splats.py`:
  - The view was centred on the mean of all Gaussians, which the background drags away from the bread. Now it centres on the point all photos look at (least squares over the optical axes) and starts at a real photo position.
  - The shader did not clamp the projection Jacobian for splats far outside the view, unlike `pgm.splats.project`.
  - 1,338 floaters sit 1–10 mm in front of the start camera. Their quads, millions of pixels wide, broke GPU clipping and filled the screen. Now the shader uses a 10 mm near plane (like `render`) and skips splats wider than 4× the window.
  - New `--crop-radius` keeps only the splats near the object.

- **High resolution, ours vs. gsplat** (0.5 scale = 1512 × 2016, 30 k steps, densify until 15 k, H100, same 8 test photos):

  | Run | PSNR (mask) | SSIM (mask) | Gaussians | Time |
  |---|---|---|---|---|
  | Ours (`splats_hq`) | 28.75 dB | 0.859 | 33,026 | 49.5 min |
  | gsplat (`gsplat_hq`) | 29.13 dB | 0.864 | 416,499 | 7.9 min |

  - The gap grows from 0.12 to 0.38 dB at the higher resolution. Most of it comes from IMG_1064 (29.6 vs. 33.0 dB); on IMG_1104 and IMG_1120 we are ahead.
  - In the close-up (`debug/partC/hq_closeup.jpg`) individual oat flakes are sharp in both. Ours is slightly softer, and the needles from run 1 are gone at this zoom.
  - Our densification nearly stops after step 7000 (33 k Gaussians), while gsplat keeps adding Gaussians until step 15,000. That's the next thing to look at for the remaining gap.

### Open / next
- Find out why our densification stalls at high resolution (gradient threshold vs. crop normalisation).
- A run with `cameras.json` (our own poses, 38 photos) for the own-vs-COLMAP comparison.
