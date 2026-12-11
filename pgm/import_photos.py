"""Import phone photos (DNG / HEIC / JPG) as JPGs with one consistent pixel layout.

    python -m pgm.import_photos ~/Downloads/IMG_11{22..57}.DNG --out data/calib

Phones store pixels in sensor orientation plus an EXIF "rotate" tag that depends on how the
phone was held. Intrinsics belong to the sensor layout, so every photo gets the *same* rotation
(the most common tag, so most photos look upright) and the tag is dropped. Photos taken with a
different lens (other 35 mm-equivalent focal length) are skipped: they need their own calibration.
DNG and HEIC are decoded with macOS `sips`.
"""
from __future__ import annotations

import argparse
import subprocess
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
from PIL import Image

ROTATIONS = {  # EXIF orientation -> rotation that displays the sensor image upright
    1: None,
    3: cv2.ROTATE_180,
    6: cv2.ROTATE_90_CLOCKWISE,
    8: cv2.ROTATE_90_COUNTERCLOCKWISE,
}
NEEDS_SIPS = {".dng", ".heic", ".heif"}


def decode(src: Path, tmp: Path, max_size: int) -> Path:
    """Path to a file OpenCV and PIL can read (sips keeps sensor layout + EXIF)."""
    if src.suffix.lower() not in NEEDS_SIPS:
        return src
    out = tmp / f"{src.stem}.jpg"
    subprocess.run(["sips", "-s", "format", "jpeg", "-s", "formatOptions", "95", "-Z", str(max_size),
                    str(src), "--out", str(out)], check=True, capture_output=True)
    return out


def exif_info(path: Path) -> tuple[int, int | None]:
    """(EXIF orientation, 35 mm-equivalent focal length)."""
    exif = Image.open(path).getexif()
    return exif.get(0x0112, 1), exif.get_ifd(0x8769).get(0xA405)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("photos", type=Path, nargs="+")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-size", type=int, default=4032, help="longest side in pixels (default: 12 MP)")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        with ThreadPoolExecutor(8) as pool:
            decoded = list(pool.map(lambda p: decode(p, Path(tmp), a.max_size), a.photos))
        info = [exif_info(d) for d in decoded]
        orientation = Counter(o for o, _ in info).most_common(1)[0][0]
        focal = Counter(f for _, f in info).most_common(1)[0][0]
        rot = ROTATIONS[orientation]
        written, size = 0, None
        for src, d, (o, f) in zip(a.photos, decoded, info):
            if f != focal:
                print(f"  {src.name}: skipped, {f} mm lens (dataset uses {focal} mm)")
                continue
            img = cv2.imread(str(d), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
            scale = a.max_size / max(img.shape[:2])
            if scale < 1:
                img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            if rot is not None:
                img = cv2.rotate(img, rot)
            if size is None:
                size = img.shape[1::-1]
            elif img.shape[1::-1] != size:
                print(f"  {src.name}: skipped, {img.shape[1]}x{img.shape[0]} differs from {size[0]}x{size[1]}")
                continue
            if o != orientation:
                print(f"  {src.name}: held differently (EXIF {o}), kept in sensor layout: looks rotated, geometry is fine")
            cv2.imwrite(str(a.out / f"{src.stem}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            written += 1
    print(f"wrote {written}/{len(a.photos)} photos ({size[0]}x{size[1]}, {focal} mm equiv.) to {a.out}")


if __name__ == "__main__":
    main()
