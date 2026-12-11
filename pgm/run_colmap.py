"""Run COLMAP's sparse reconstruction on a dataset (reference poses for B and C).

    python -m pgm.run_colmap dataset/                      # COLMAP estimates intrinsics
    python -m pgm.run_colmap dataset/ --calib calib.json   # intrinsics fixed to our calibration

Output: dataset/colmap/{database.db, sparse/0, sparse_txt}. COLMAP poses are world -> camera
in an arbitrary frame and scale, and COLMAP puts pixel centres at +0.5 (cx_colmap = cx_opencv + 0.5).
"""
from __future__ import annotations

import argparse
import json
import shutil
import struct
import subprocess
from functools import cache
from pathlib import Path


def colmap(*args: str) -> None:
    print("$ colmap", " ".join(args), flush=True)
    subprocess.run(["colmap", *args], check=True)


@cache
def options(command: str) -> str:
    """Help text of `colmap <command> -h` (`colmap -h` for an empty command)."""
    out = subprocess.run(["colmap", *filter(None, [command]), "-h"], capture_output=True, text=True)
    return out.stdout + out.stderr  # COLMAP 4 prints help to stderr


def pick(command: str, *names: str) -> str | None:
    """First option name this COLMAP version accepts (names changed across releases)."""
    return next((n for n in names if f"--{n}" in options(command)), None)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--calib", type=Path, help="fix intrinsics to this calib.json")
    ap.add_argument("--masks", action="store_true", help="ignore background using dataset/masks/*.png")
    ap.add_argument("--cpu", action="store_true",
                    help="disable GPU feature extraction/matching (automatic if COLMAP has no GPU support)")
    ap.add_argument("--overwrite", action="store_true", help="delete an existing dataset/colmap")
    a = ap.parse_args(argv)

    if shutil.which("colmap") is None:
        raise SystemExit("colmap not found on PATH (macOS: brew install colmap)")
    images = a.dataset / "images"
    out = a.dataset / "colmap"
    if out.exists():
        if not a.overwrite:
            raise SystemExit(f"{out} exists; pass --overwrite to redo")
        shutil.rmtree(out)
    out.mkdir(parents=True)
    db = out / "database.db"

    extract = ["feature_extractor", "--database_path", str(db), "--image_path", str(images),
               "--ImageReader.single_camera", "1"]
    mapper_extra = []
    if a.calib:
        c = json.loads(a.calib.read_text())
        (fx, _, cx), (_, fy, cy), _ = c["K"]
        k1, k2, p1, p2, k3 = c["dist"]
        params = [fx, fy, cx + 0.5, cy + 0.5, k1, k2, p1, p2]
        model = "OPENCV"
        if k3 != 0:
            model, params = "FULL_OPENCV", params + [k3, 0.0, 0.0, 0.0]
        extract += ["--ImageReader.camera_model", model,
                    "--ImageReader.camera_params", ",".join(f"{v:.10g}" for v in params)]
        for name in ("ba_refine_focal_length", "ba_refine_principal_point", "ba_refine_extra_params"):
            opt = pick("mapper", f"Mapper.{name}")
            if opt is None:
                print(f"warning: this COLMAP has no --Mapper.{name}; intrinsics may be refined")
            else:
                mapper_extra += [f"--{opt}", "0"]
    else:
        extract += ["--ImageReader.camera_model", "OPENCV"]

    if a.masks:
        mask_dir = out / "masks"
        mask_dir.mkdir()
        for img in sorted(images.iterdir()):
            m = a.dataset / "masks" / f"{img.stem}.png"
            if m.exists():
                shutil.copy(m, mask_dir / f"{img.name}.png")  # COLMAP naming: <image name>.png, 0 = ignore
        extract += ["--ImageReader.mask_path", str(mask_dir)]

    match = ["exhaustive_matcher", "--database_path", str(db)]
    if a.cpu or "without GPU" in options(""):  # e.g. the Homebrew build on macOS
        for cmd, names in ((extract, ("FeatureExtraction.use_gpu", "SiftExtraction.use_gpu")),
                           (match, ("FeatureMatching.use_gpu", "SiftMatching.use_gpu"))):
            opt = pick(cmd[0], *names)
            if opt is None:
                raise SystemExit(f"this COLMAP has none of {names} for {cmd[0]}")
            cmd += [f"--{opt}", "0"]
        # COLMAP 4.2's default CPU matcher crashes in faiss (inverted_list_context assertion).
        if pick("exhaustive_matcher", "SiftMatching.cpu_brute_force_matcher"):
            match += ["--SiftMatching.cpu_brute_force_matcher", "1"]

    colmap(*extract)
    colmap(*match)
    (out / "sparse").mkdir()
    colmap("mapper", "--database_path", str(db), "--image_path", str(images),
           "--output_path", str(out / "sparse"), *mapper_extra)

    models = [p for p in (out / "sparse").iterdir() if p.is_dir()]
    if not models:
        raise SystemExit("COLMAP did not reconstruct anything")
    sizes = {p: n_registered(p) for p in models}
    best = max(models, key=sizes.get)
    if len(models) > 1:
        print("warning: COLMAP split the scene into", len(models), "models (",
              ", ".join(f"{p.name}: {n} images" for p, n in sizes.items()), "); converting", best.name)
    (out / "sparse_txt").mkdir()
    colmap("model_converter", "--input_path", str(best), "--output_path", str(out / "sparse_txt"),
           "--output_type", "TXT")
    print(f"done: {out / 'sparse_txt'} ({sizes[best]} of {len(list(images.iterdir()))} images registered)")


def n_registered(model: Path) -> int:
    """Number of registered images: images.bin starts with a uint64 count."""
    with open(model / "images.bin", "rb") as f:
        return struct.unpack("<Q", f.read(8))[0]


if __name__ == "__main__":
    main()
