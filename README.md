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

### Person C: Gaussian splat trainer
- Projection of 3D covariances to 2D.
- Differentiable rasteriser in PyTorch (depth sorting, alpha compositing).
- Training loop: L1 + SSIM loss, Adam, initialised from `points.ply`.
- Densification and pruning.
- Export to `.ply`, a turntable video and a web viewer.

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
