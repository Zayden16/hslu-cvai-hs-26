"""GPU runs on Modal (modal.com): Gaussian splat training, the turntable video, and the gsplat reference.

    modal run modal_app.py --dataset data/bread                          # train + video, results -> data/bread/splats
    modal run modal_app.py --dataset data/bread --args "--iters 30000" --run splats_30k --gpu A10G
    modal run modal_app.py --dataset data/bread --no-video
    modal run modal_app.py --dataset data/bread --method gsplat          # reference -> data/bread/gsplat
    modal run --detach modal_app.py --dataset data/bread --run splats_hq --gpu H100 --args "--scale 0.5 --iters 30000"
    modal run modal_app.py --dataset data/bread --run splats_hq --fetch  # download a finished run only

Long runs: use --detach. The GPU job is spawned, so with --detach it keeps running even if the
local client stops (laptop asleep, network drop, terminal closed); download the results later
with --fetch. Without --detach, Modal stops the whole app, job included, when the client exits.

What happens:
1. The dataset's inputs (images/, masks/, cameras_colmap.json, points*.ply, split.json) are uploaded to
   the Modal volume "pgm-data" under the dataset's folder name. Files already there with the same
   size are skipped, so a second run uploads nothing.
2. On a GPU container: python -m pgm.train_splats <dataset> --device cuda --out <dataset>/<run> <args>,
   then python -m pgm.export_splats video (unless --no-video). With --method gsplat it runs
   python -m pgm.gsplat_reference instead, in an image with gsplat 1.5.3 compiled from source for
   torch 2.4 / CUDA 12.4 (the first build takes a while, then it is cached). The local pgm/ package
   is shipped with every run, so code changes need no image rebuild.
3. Everything in <dataset>/<run> on the volume is downloaded to the same place locally.

One-time setup: pip install modal && modal token new.
"""
from __future__ import annotations

import shlex
from pathlib import Path

import modal

app = modal.App("pgm-splats")
volume = modal.Volume.from_name("pgm-data", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "libglib2.0-0")
    .pip_install("numpy>=1.24", "opencv-contrib-python-headless>=4.8", "torch>=2.1", "plyfile>=1.0")
    .add_local_python_source("pgm")
)
gsplat_image = (  # prebuilt gsplat wheels exist only for Python 3.10, which Modal no longer supports
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("git", "clang", "libglib2.0-0")
    .pip_install("torch==2.4.1", index_url="https://download.pytorch.org/whl/cu124")
    .pip_install("numpy>=1.24", "opencv-contrib-python-headless>=4.8", "plyfile>=1.0", "ninja", "jaxtyping", "rich", "setuptools", "wheel")
    .env({"TORCH_CUDA_ARCH_LIST": "8.0;8.6;8.9;9.0"})  # A100, A10G, L4, H100
    .run_commands("pip install --no-build-isolation git+https://github.com/nerfstudio-project/gsplat.git@v1.5.3")
    .add_local_python_source("pgm")
)
VOL = "/vol"
INPUTS = ("images", "masks", "cameras_colmap.json", "points.ply", "points_colmap.ply", "split.json")


@app.function(image=image, gpu="L4", volumes={VOL: volume}, timeout=4 * 3600)
def train(name: str, run: str, train_args: list[str], video: bool) -> None:
    import subprocess
    import sys

    volume.reload()
    ds = f"{VOL}/{name}"
    subprocess.run([sys.executable, "-m", "pgm.train_splats", ds, "--device", "cuda", "--out", f"{ds}/{run}",
                    *train_args], check=True)
    volume.commit()
    if video:
        subprocess.run([sys.executable, "-m", "pgm.export_splats", "video", f"{ds}/{run}/splats.ply",
                        "--cameras", f"{ds}/cameras_colmap.json", "--device", "cuda"], check=True)
        volume.commit()


@app.function(image=gsplat_image, gpu="L4", volumes={VOL: volume}, timeout=4 * 3600)
def reference(name: str, run: str, train_args: list[str]) -> None:
    import subprocess
    import sys

    volume.reload()
    ds = f"{VOL}/{name}"
    subprocess.run([sys.executable, "-m", "pgm.gsplat_reference", ds, "--out", f"{ds}/{run}", *train_args], check=True)
    volume.commit()


def upload(local: Path, name: str) -> None:
    files = []
    for item in INPUTS:
        p = local / item
        if not p.exists():
            raise SystemExit(f"missing {p} (run Part B first)")
        files += sorted(f for f in p.iterdir() if f.is_file()) if p.is_dir() else [p]
    try:
        have = {e.path.lstrip("/"): e.size for e in volume.listdir(name, recursive=True)}
    except Exception:  # the dataset is not on the volume yet
        have = {}
    todo = [f for f in files if have.get(f"{name}/{f.relative_to(local).as_posix()}") != f.stat().st_size]
    if todo:
        with volume.batch_upload(force=True) as batch:
            for f in todo:
                batch.put_file(f, f"/{name}/{f.relative_to(local).as_posix()}")
    print(f"uploaded {len(todo)} of {len(files)} input files to volume pgm-data:/{name}")


def download(local: Path, name: str, run: str) -> None:
    n = 0
    for e in volume.listdir(f"{name}/{run}", recursive=True):
        if e.type != modal.volume.FileEntryType.FILE:
            continue
        dst = local / Path(e.path.lstrip("/")).relative_to(name)
        dst.parent.mkdir(parents=True, exist_ok=True)
        with open(dst, "wb") as fh:
            volume.read_file_into_fileobj(e.path, fh)
        n += 1
    print(f"downloaded {n} files to {local / run}")


@app.local_entrypoint()
def main(dataset: str = "data/bread", run: str = "", args: str = "", gpu: str = "L4", video: bool = True,
         method: str = "ours", fetch: bool = False):
    local = Path(dataset)
    if method not in ("ours", "gsplat"):
        raise SystemExit(f"--method must be ours or gsplat, not {method}")
    run = run or ("splats" if method == "ours" else "gsplat")
    if fetch:
        download(local, local.name, run)
        return
    upload(local, local.name)
    if method == "ours":
        call = train.with_options(gpu=gpu).spawn(local.name, run, shlex.split(args), video)
    else:
        call = reference.with_options(gpu=gpu).spawn(local.name, run, shlex.split(args))
    print(f"started {call.object_id}; if this client stops, fetch the results later with --run {run} --fetch")
    call.get()
    download(local, local.name, run)
