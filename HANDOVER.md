# Handover to Person B (iteration 1 MVP)

> Part A → B. Part B's tools are described in the README (Person B workflow); the handoff from B to C is in [HANDOFF.md](HANDOFF.md).

Everything Part B needs to start: one dataset, camera poses from two sources, and the shared formats. The data is rough (first capture, see "Known issues"). It will be retaken later, but the formats won't change, so code written against it keeps working.

## Setup

```bash
git clone <repo> && cd hslu-cvai-hs-26
python3 -m venv .venv && source .venv/bin/activate   # Python 3.10+
pip install -r requirements.txt
python -m pytest                                      # 15 tests, ~8 s
```

Unzip `bread_handover.zip` into the repo root. That gives you:

```
data/calib.json                  our calibration (K, dist, error stats)
data/bread/images/*.jpg          57 photos, 3024x4032, iPhone 17 Pro main lens
data/bread/cameras.json          OUR poses: 38 of 57 photos, from the marker mat
data/bread/colmap/sparse/1/      COLMAP model, binary: all 57 photos registered
data/bread/colmap/sparse_txt/    the same model as text (cameras.txt, images.txt, points3D.txt)
```

## The scene

A bread roll (~10 cm across, ~6 cm tall) on an iPad Pro 11" that shows the ArUco marker ring (`targets/marker_mat_ipad.json`). The iPad lies on a car tyre. The camera was walked around the object; nothing in the scene moved.

## Conventions (README → "Data formats")

- **`cameras.json`:**
  - `R`, `t` map world → camera: `x_cam = R @ X + t`, camera centre `C = -R.T @ t`.
  - Frames also carry `rms_px` and `markers`; ignore them if you don't need them.
- **World frame:** millimetres, origin at the centre of the iPad screen, Z up out of the screen. The object sits at the origin. A safe carving box is X, Y ∈ [−70, 70] mm, Z ∈ [0, 90] mm.
- **Pixels:** OpenCV convention (integer = pixel centre). COLMAP uses +0.5: `cx_opencv = cx_colmap − 0.5`.
- **Image orientation:** all photos have the same pixel layout as stored by the sensor (EXIF orientation is baked in and removed). IMG_1114, 1115 and 1119 look rotated because the phone was held differently. Their geometry is correct; don't rotate them.

## Pose quality (measured)

| | Ours (`cameras.json`) | COLMAP |
|---|---|---|
| Photos posed | 38 / 57 | 57 / 57 |
| Frame / scale | metric mm, Z up | arbitrary |
| Intrinsics | fx 2863, fy 2860, cx 1511.8, cy 2033.7 | fx 2937, fy 2939, cx = cy = image centre |

- **Ours vs. COLMAP**, after a similarity alignment on the 38 common photos: median 0.92° rotation and 3.3 mm camera centre difference. Worst: 4.9° and 17.5 mm (IMG_1081). Cameras are about 270 mm from the object.
- **COLMAP is probably the more accurate of the two here.** Our calibration only had 6 sharp views.

## Suggested order for Part B

1. **COLMAP → `cameras.json` converter.** Parse `sparse_txt` (quaternions are `qw qx qy qz`, world → camera). Then align COLMAP's frame to ours with a similarity transform (Umeyama on the camera centres of the 38 shared photos). That gives all 57 photos in the metric, Z-up frame, which is the best pose set for carving.
2. **Frustum visualisation** of both pose sets; they should overlap after alignment.
3. **Masks:** the bread is brown on a white screen. The background behind it (tyre, room) is dark/brown, so a plain colour threshold won't be enough. GrabCut seeded from a box is a good start.
4. **Visual hull / space carving** → `points.ply` (xyz + rgb).
5. **Evaluation:** pose error ours vs. COLMAP (the numbers above are your baseline), later PSNR/SSIM.

## Known issues (Person A will retake)

- **The bread is larger than the free centre of the marker ring.** It covers some markers, so 19 photos have no pose of ours.
- **Lamp glare** on the iPad and **motion blur** (dim light, handheld): marker corners carry ~2 px of noise at 12 MP.
- **Autofocus wasn't locked,** so the focal length varies slightly per photo. The calibration was also shot with only 6 sharp views.
- Our poses were made with a looser RANSAC threshold than the default (`--thresh-px 5 --max-rms 3`).

Questions → Person A. The project log is in `journal.md`.
