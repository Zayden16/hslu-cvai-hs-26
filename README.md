# Photogrammetry from scratch

A three-person project for HSLU CVAI (HS26). We photograph a small object on a turntable, recover the camera poses, build a coarse 3D model, and train a 3D Gaussian Splatting model on it. The core algorithms (camera calibration, pose estimation, visual hull, the differentiable rasteriser) are our own code. COLMAP and gsplat are only used as a reference to check our results against.

## Pipeline

```mermaid
flowchart LR
  cap[Capture<br/>turntable photos] --> calib[Calibration<br/>Zhang, ChArUco]
  cap --> poses[Poses<br/>ArUco + own PnP]
  calib --> poses
  cap --> colmap[COLMAP<br/>reference]
  colmap --> conv[COLMAP → cameras.json]
  poses --> cams[(cameras.json)]
  conv --> cams
  cap --> masks[Masks]
  cams --> hull[Visual hull /<br/>space carving]
  masks --> hull
  hull --> ply[(points.ply)]
  cams --> gs[Gaussian splat<br/>trainer]
  ply --> gs
  gs --> out[.ply export, turntable<br/>video, web viewer]
  gs --> eval[Evaluation<br/>PSNR / SSIM / pose error]
  colmap --> eval
```

## Requirements

- Python 3.10+
- NumPy, OpenCV (`opencv-contrib-python` for ArUco/ChArUco), PyTorch, plyfile, matplotlib
- COLMAP, used only for the reference reconstruction

```bash
python3 -m venv .venv && source .venv/bin/activate   # or: uv venv --python 3.12 .venv
pip install -r requirements.txt
python -m pytest                                      # synthetic tests, a few seconds
```

Code lives in the `pgm/` package. Run the tools from the repo root as `python -m pgm.<tool>`.

## Data formats

Each dataset lives in its own folder:

```
dataset/
  images/*.jpg      input photos
  masks/*.png       object masks, same file stem as the image, 255 = object, 0 = background
  cameras.json      intrinsics + per-frame poses
  points.ply        initial point cloud (xyz + rgb)
  cameras_colmap.json  COLMAP's poses converted into our frame (all registered photos)
  split.json        train/test photos for the evaluation
```

`cameras.json`:

```json
{
  "K": [[fx, 0, cx], [0, fy, cy], [0, 0, 1]],
  "dist": [k1, k2, p1, p2, k3],
  "W": 4000,
  "H": 3000,
  "frames": [
    { "file": "images/0001.jpg", "R": [[...], [...], [...]], "t": [tx, ty, tz] }
  ]
}
```

- `R` and `t` map **world → camera**: `x_cam = R @ x_world + t`.
- Camera centre in world coordinates: `C = -R.T @ t`.
- `dist` uses the OpenCV order `k1, k2, p1, p2, k3`.
- Pixel coordinates follow OpenCV: integer coordinates are pixel centres. COLMAP puts pixel centres at +0.5, so `cx_colmap = cx_opencv + 0.5`.
- World frame = the marker mat, in millimetres: origin at the mat centre, X to the right, Y towards the top edge of the page, Z up out of the paper.
- `estimate_poses` adds `rms_px` (reprojection error) and `markers` (markers used) to each frame. Other tools can ignore these fields.

`points.ply`: vertex properties `x, y, z` (float) and `red, green, blue` (uchar).

## Who does what

### Person A: capture, calibration, poses
- Print a ChArUco board and 6–8 ArUco markers on matte paper, and measure their size in mm.
- Choose a matte, colourful object with plenty of texture.
- Set up a tripod, soft lighting and a plain backdrop. Put every camera setting on manual (focus, exposure, ISO, white balance).
- Take calibration photos with the board at many different angles.
- Shoot the dataset: 2–3 height rings, 60–120 photos in total, with markers visible in every photo.
- Run COLMAP once early, so B and C can start before our own poses are ready.
- Write the calibration (Zhang's method) and the marker detection + PnP code that produce `cameras.json`.

#### Person A workflow

1. **Targets.** Ready-made PDFs are in `targets/`: a 9×6 ChArUco board on A4 and an A3 turntable mat with 8 markers (ids 100–107) in a ring. To regenerate them with other sizes, run `python -m pgm.make_targets --help`. Print at 100% / actual size on matte paper and glue them flat onto stiff card. Check the 100 mm scale bar, then measure a board square and a mat marker with a ruler.

   **No printer (iteration 1):** show both targets on screens instead: the board on a monitor or laptop, the mat on a tablet lying on the turntable. You need each display's native resolution and the width of its visible area, measured with a ruler:
   ```bash
   python -m pgm.make_targets --out targets \
       --board-screen <W_PX> <H_PX> <WIDTH_MM> --mat-screen <W_PX> <H_PX> <WIDTH_MM>
   ```
   This writes `targets/charuco_screen.{png,json}` and `targets/marker_mat_screen.{png,json}`. Open each PNG full-screen with no UI showing. A notch or letterboxing scales the image a little, so always measure one square and one marker on the screen and pass them as `--square-mm` and `--marker-mm`. In the commands below, use `--board targets/charuco_screen.json` and `--mat targets/marker_mat_screen.json`.
   - Turn brightness up and auto-lock off. Keep lamps out of the screen reflection, because glare hides markers. If you see moiré stripes, change the distance or angle a little. Don't refocus.
   - The tablet must not slide on the turntable. The free centre inside the marker ring is about 9 cm across on a 10–11" tablet (`make_targets` prints the exact value), so the object has to fit inside it. Larger objects need the printed A3 mat. Reflections of the object in the glass can confuse COLMAP and the masks, so a matte screen protector helps.
2. **Calibration photos.** Use the same camera settings as the dataset (focus, zoom, resolution, orientation). Take 20–40 photos with the board tilted up to ~45° in every direction and covering every part of the frame, especially the corners.
   ```bash
   python -m pgm.calibrate data/calib --board targets/charuco_board.json --square-mm <measured> \
       --out data/calib.json --debug-dir debug/calib --compare-opencv
   ```
   Aim for RMS < 0.5 px and corner coverage > 70%. Views above `--max-view-rms` (default 1 px) are dropped automatically. Green circles in the debug images are detected corners, red crosses are reprojected ones.
3. **Dataset.** Put the object in the middle of the mat, which turns with the turntable. Shoot 2–3 rings at roughly 25°, 45° and 65° elevation. Keep at least 2 markers visible in every photo. Save the photos to `data/<name>/images/`.
   ```bash
   python -m pgm.estimate_poses data/<name> --calib data/calib.json --mat targets/marker_mat.json \
       --marker-mm <measured> --debug-dir debug/poses --compare-opencv
   ```
   This writes `data/<name>/cameras.json` and prints elevation, azimuth and distance for each photo. In the debug images the axes are drawn at the mat origin (X red, Y green, Z blue, 50 mm long). Photos with fewer than 2 markers or a reprojection RMS above 2 px are skipped and listed.
4. **COLMAP reference.** Needs COLMAP (`brew install colmap`). Writes to `data/<name>/colmap/sparse_txt`.
   ```bash
   python -m pgm.run_colmap data/<name>                            # COLMAP estimates intrinsics
   python -m pgm.run_colmap data/<name> --calib data/calib.json    # intrinsics fixed to ours
   ```
   Add `--masks` once B's masks exist, so COLMAP ignores the static background. With a COLMAP built without GPU support (e.g. Homebrew), CPU mode and the brute-force matcher are switched on automatically. 57 photos take about 12 minutes. If the scene splits into several models, the largest one is converted.

| Module | Own implementation |
|---|---|
| `pgm/camera.py` | Rodrigues, OpenCV distortion model and iterative undistortion, `cameras.json` I/O |
| `pgm/lm.py` | Levenberg–Marquardt, finite-difference Jacobians |
| `pgm/homography.py` | Normalized DLT and geometric refinement |
| `pgm/zhang.py` | Zhang: closed-form K from the image of the absolute conic, extrinsics, radial initialisation, full bundle refinement, parameter σ |
| `pgm/pnp.py` | Planar homography PnP or DLT, RANSAC over whole markers, LM refinement |
| `pgm/targets.py` | Target layout and rendering. Detection uses OpenCV ArUco, the only OpenCV algorithm in the pipeline |

OpenCV's `calibrateCamera` and `solvePnP` are used only by `--compare-opencv` and by the tests. On synthetic data our results match them to within 0.01 px and 0.001 mm.

### Person B: reconstruction and evaluation
- COLMAP → `cameras.json` converter.
- Camera frustum visualisation, to sanity-check the poses.
- Object masks.
- Visual hull / space carving → `points.ply`.
- Evaluation: PSNR/SSIM of our pipeline vs. COLMAP + gsplat, and pose error vs. COLMAP.

#### Person B workflow

0. **Synthetic dataset (optional).** It has the same layout as a real dataset, plus the ground truth in `truth/`. Every tool below can be checked against it.
   ```bash
   python -m pgm.make_synthetic data/synth        # 57 photos at 1512x2016, ~6 min on an M1 Pro
   ```
   - The scene copies the real capture: a bread roll larger than the free centre, the iPad marker ring, a dark tyre, a brown floor, lamp glare, and three photos held rotated.
   - About a third of the photos get camera shake, so our marker poses fail on some of them, as in the real set.
   - The calibration in `calib.json` is deliberately off (fx −2.5 %, cy +18 px).
   - `cameras.json` comes from running `pgm.estimate_poses` on the renders.
   - `colmap/sparse_txt` is a COLMAP-style model in a random frame and scale.
1. **COLMAP → `cameras.json`.** This writes `cameras_colmap.json` with all registered photos in our frame (mm, Z up), plus `points_colmap.ply`.
   ```bash
   python -m pgm.colmap_to_cameras data/<name>    # aligns to data/<name>/cameras.json
   ```
   - The alignment is a similarity transform (Umeyama) on the camera centres of the photos both pose sets share. Outliers above 3× the median residual are dropped once.
   - The tool prints how far our poses and COLMAP's differ after alignment.
   - It also runs a self-check: COLMAP's own 2D observations are reprojected with the converted cameras. The error must match the one COLMAP stored. If it doesn't, a convention (quaternion order, +0.5 px, scale) is wrong.
   - **The metric scale comes from our marker poses.** A focal length that is too small (ours: 2863 vs. COLMAP's 2937) puts our cameras too close, so the whole result shrinks by about as much. Use COLMAP's intrinsics for the marker poses and align again:
     ```bash
     python -m pgm.colmap_to_cameras data/<name> --calib-out data/<name>/calib_colmap.json
     python -m pgm.estimate_poses data/<name> --calib data/<name>/calib_colmap.json --mat targets/marker_mat_ipad.json \
         --thresh-px 5 --max-rms 3 --out data/<name>/cameras_kcolmap.json
     python -m pgm.colmap_to_cameras data/<name> --align-to data/<name>/cameras_kcolmap.json
     ```
     On the synthetic set this cut the camera position error from 6.2 mm to 0.5 mm (see `journal.md`).
2. **Frustums.** Each pose set gets its own colour. The thick edge is the top of the photo. `--links` joins the same photo in the first two sets.
   ```bash
   python -m pgm.show_cameras data/<name>/cameras.json data/<name>/cameras_colmap.json --links \
       --points data/<name>/points.ply --out debug/cameras.png      # --show for an interactive window
   ```
3. **Masks and visual hull, in two passes.** The masks go to `masks/<stem>.png` (255 = object) and the hull to `points.ply` (surface voxels, mm, coloured from the photos).
   ```bash
   python -m pgm.masks data/<name> --cameras data/<name>/cameras_colmap.json --debug-dir debug/masks
   python -m pgm.carve data/<name> --cameras data/<name>/cameras_colmap.json         # first hull
   python -m pgm.masks data/<name> --cameras data/<name>/cameras_colmap.json --hull data/<name>/points.ply \
       --debug-dir debug/masks
   python -m pgm.carve data/<name> --cameras data/<name>/cameras_colmap.json         # final hull
   ```
   GrabCut is seeded from the geometry instead of a hand-drawn rectangle:
   - Outside the projected carving box is background.
   - White screen pixels and black marker cells are background.
   - A small cylinder at the origin is object.

   The box is generous, so dark background right behind the object (the tyre) can end up in a mask. The first hull is hardly affected by such a mask, because the other photos carve that region away. The second pass then only allows the object inside the hull's silhouette plus 2 %.

   `carve` removes a voxel when it falls outside the mask in more than `--max-miss` photos (default 2). This tolerates a single bad mask or a slightly wrong pose. It prints:
   - the hull's size and volume;
   - a warning if the hull touches the box;
   - for every photo, how well the hull's silhouette matches the mask (IoU). A photo below 0.9 has a bad mask or pose.

   Check the overlays in `debug/masks`: green is the mask, yellow the allowed region, blue the core.

   Don't run `run_colmap --masks` on a walk-around capture: the static background helps COLMAP there.
4. **Frustums with the hull:** rerun step 2 with `--points data/<name>/points.ply`.
5. **Evaluation.**
   ```bash
   python -m pgm.evaluate poses data/<name>/cameras_colmap.json data/<name>/cameras.json    # ours vs. COLMAP
   python -m pgm.evaluate split data/<name> --every 8      # split.json: test photos the trainer must not see
   python -m pgm.evaluate images <render dir> data/<name> --split data/<name>/split.json --masks data/<name>/masks
   python -m pgm.evaluate masks data/synth/masks data/synth/truth/masks                    # synthetic only
   ```

| Module | Own implementation |
|---|---|
| `pgm/colmap_io.py` | COLMAP text model reader/writer, quaternion ↔ rotation matrix, COLMAP ↔ OpenCV intrinsics |
| `pgm/align.py` | Umeyama similarity (with one trimming pass), pose transform, pose comparison |
| `pgm/carve.py` | Voxel space carving with miss tolerance, fold-over-safe projection, surface normals and colouring, silhouette check |
| `pgm/metrics.py` | PSNR, SSIM (Wang et al., matches `cv2.quality` to 1e-6), IoU |
| `pgm/make_synthetic.py` | Sphere-traced renderer of the bread scene, fake COLMAP model |

`pgm/masks.py` uses OpenCV's GrabCut, as suggested in the handover; the seeds and post-processing are our own.

### Person C: Gaussian splat trainer

[HANDOFF.md](HANDOFF.md) describes the inputs from Part B, the camera and pixel conventions, and how renders are evaluated.

#### Person C workflow

All GPU work runs on [Modal](https://modal.com). One-time setup: `pip install modal && modal token new`.

1. **Train on a GPU.** This uploads the dataset's inputs to the Modal volume `pgm-data` (only files that changed), trains on an L4, renders the turntable video, and downloads everything to `data/<name>/splats/`.
   ```bash
   modal run modal_app.py --dataset data/<name>                                   # 7000 steps
   modal run modal_app.py --dataset data/<name> --args "--iters 30000" --run splats_30k --gpu A10G
   ```
   For long runs, add `--detach` after `modal run`. Without it, Modal cancels the GPU job when your laptop sleeps or loses the network. If the local client is gone when a detached job finishes, download the results with `modal run modal_app.py --dataset data/<name> --run <run> --fetch`.

   The same trainer runs locally too, on Apple's MPS or the CPU: `python -m pgm.train_splats data/<name>`. Useful for quick checks with `--iters 500 --scale 0.125`.
2. **Results** in `data/<name>/splats/`:
   - `splats.ply`: the trained model, in the `.ply` layout of the 3DGS reference code (positions in mm, log scales, logit opacities, SH degree 3). Viewers such as SuperSplat open it.
   - `eval.csv`: PSNR and SSIM of the 8 test photos, inside the mask.
   - `eval/renders`: the test views as rendered. `eval/gt`: the same views from the undistorted photos.
   - `turntable.mp4`: a full circle around the object.
   - `train.json`: the settings, the number of Gaussians and the training time.
3. **Web viewer.** This writes one HTML file with the splats embedded. Open it in any browser with WebGL2; no server needed.
   ```bash
   python -m pgm.export_splats viewer data/<name>/splats/splats.ply --cameras data/<name>/cameras_colmap.json
   ```
   With `--cameras`, the viewer starts at a real photo position and orbits around the point all photos look at. For a model trained on full photos (the gsplat reference), add `--crop-radius 100` to keep only the splats within 100 mm of the object. The background is only correct as seen from the photo positions; from outside the ring of cameras it turns into streaks.
4. **Video only**, for example at a different elevation (GPU, so on Modal by default; locally add `--device mps`):
   ```bash
   python -m pgm.export_splats video data/<name>/splats/splats.ply --elevation 15 --out debug/low.mp4
   ```

How the training works (`python -m pgm.train_splats --help` lists every option):
- **Data.** The photos and masks are undistorted, scaled to `--scale` (default 0.25, so 756 × 1008), and cropped to the mask with a margin. The principal point moves with the crop.
- **Masked training.** Pixels outside the mask are replaced by a random colour every step, and the render uses the same colour as its background. Gaussians therefore have to stay transparent outside the object, and only the object is modelled.
- **Loss and optimiser** as in 3DGS: 0.8 L1 + 0.2 (1 − SSIM), Adam with the paper's learning rates. The position learning rate is scaled by the scene size and decays exponentially. The SH degree goes up by one every 1000 steps, to 3.
- **Densification** every 100 steps until half the run: a Gaussian whose average 2D position gradient is above 2e-4 is cloned if it is small (≤ 1 % of the scene size) and split in two if it is large. Nearly transparent Gaussians are pruned, and from the first opacity reset (step 3000) very large ones too.
- **Evaluation.** The test photos from `split.json` are rendered full-frame on white and scored inside their masks, shrunk by 2 px. Edge pixels mix bread and background, and the background isn't modelled.

| Module | Own implementation |
|---|---|
| `pgm/splats.py` | Gaussian parameters, spherical harmonics, projection of the 3D covariance to 2D (EWA: J W Σ Wᵀ Jᵀ), `.ply` I/O |
| `pgm/rasterize.py` | Differentiable tile rasteriser in plain PyTorch: tile binning, depth sort, front-to-back alpha compositing; autograd gives the backward pass |
| `pgm/train_splats.py` | Data loading, masked L1 + SSIM training, densify / clone / split / prune, opacity reset, test renders |
| `pgm/export_splats.py` | Turntable video, WebGL2 viewer (EWA projection in the vertex shader, CPU depth sort) |
| `modal_app.py` | GPU runs on Modal |

**Reference "COLMAP + gsplat".** `modal run modal_app.py --dataset data/<name> --method gsplat` trains with the gsplat library (`pgm/gsplat_reference.py`) and writes `data/<name>/gsplat/`, scored exactly like our trainer.
- Same data and splits, but with COLMAP's sparse points as initialisation and full images without masks.
- gsplat's `rasterization()` and `DefaultStrategy`, with simple_trainer's settings.
- The same `--scale` and `--iters` options as ours, so you can run both at matching settings.

## Presentation

`presentation/index.html` is a reveal.js deck (~10 min, reveal.js vendored, works offline). Open it in a browser; press **S** for speaker notes with a time budget per slide, **F** for full screen.

## Capture tips

- Don't change focus, zoom or exposure after calibrating. The intrinsics are only valid for those settings.
- Use one photo orientation for everything (lock rotation). A portrait photo has different intrinsics from a landscape one.
- Turn off digital stabilisation and lens correction if the camera allows it.
- At very low elevations the markers are seen at grazing angles and the far ones are hidden behind the object. Keep the lowest ring above ~20°.
- Avoid shiny or see-through objects. They break both feature matching and the masks.
- Keep the object fully in frame and the markers sharp. Blurry markers lead to bad poses.

## References

- Z. Zhang, *A Flexible New Technique for Camera Calibration*, TPAMI 2000.
- S. Garrido-Jurado et al., *Automatic generation and detection of highly reliable fiducial markers under occlusion*, Pattern Recognition 2014.
- R. Hartley, A. Zisserman, *Multiple View Geometry in Computer Vision*, 2nd ed., 2004.
- A. Laurentini, *The Visual Hull Concept for Silhouette-Based Image Understanding*, TPAMI 1994.
- B. Kerbl et al., *3D Gaussian Splatting for Real-Time Radiance Field Rendering*, SIGGRAPH 2023.
