"""Turntable video and a self-contained web viewer for trained splats.

    python -m pgm.export_splats video  data/bread/splats/splats.ply      # -> turntable.mp4 next to the .ply
    python -m pgm.export_splats viewer data/bread/splats/splats.ply      # -> viewer.html next to the .ply
    python -m pgm.export_splats viewer data/bread/splats/splats.ply --cameras data/bread/cameras_colmap.json \
        --out presentation/media/splats.js                               # -> data for the live viewer on the slide

video:  renders a full circle around the object (world Z is up) with our rasteriser. Distance and
        elevation default to the median of the photos' cameras (--cameras); the focal length is
        chosen so the object fills about 70 % of the frame height. Uses ffmpeg (H.264) if it is
        installed, otherwise OpenCV's MPEG-4 writer.
viewer: one HTML file with the splats embedded, rendered with WebGL2 in the browser: each splat's
        3D covariance is projected to 2D in the vertex shader (the same EWA formula as
        pgm.splats.project), drawn as a screen-space ellipse and blended back to front after a
        depth sort on the CPU. Colours are the degree-0 (view-independent) part of the SH.
        Open it directly in a browser; it needs no server.
"""
from __future__ import annotations

import argparse
import base64
import json
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import torch

from .camera import load_cameras
from .splats import SH_C0, covariance3d, load_ply, render, sh_degree_of
from .train_splats import pick_device


def camera_focus(cameras: Path) -> tuple[np.ndarray, float]:
    """The point closest to all optical axes (least squares) and the median camera distance to it."""
    frames = load_cameras(cameras)["frames"]
    C = np.array([-f["R"].T @ f["t"] for f in frames])
    P = [np.eye(3) - np.outer(f["R"][2], f["R"][2]) for f in frames]  # projects off each viewing axis
    p = np.linalg.solve(sum(P), sum(Pi @ Ci for Pi, Ci in zip(P, C)))
    return p, float(np.median(np.linalg.norm(C - p, axis=1)))


def object_frame(splats: dict, cameras: Path | None) -> tuple[np.ndarray, float]:
    """Centre and radius (95 % of the Gaussians) of the object.

    With cameras, the centre is the point all photos look at, and only Gaussians closer than half
    the camera distance count: a model trained on full photos is mostly background. Without
    cameras, the centre is the opacity-weighted mean of all Gaussians.
    """
    xyz = splats["means"].numpy()
    if cameras is None:
        w = torch.sigmoid(splats["opacities"]).numpy()
        c = (xyz * w[:, None]).sum(0) / w.sum()
        d = np.linalg.norm(xyz - c, axis=1)
    else:
        c, cam_dist = camera_focus(cameras)
        d = np.linalg.norm(xyz - c, axis=1)
        d = d[d < 0.5 * cam_dist]
    return c, float(np.percentile(d, 95))


def crop(splats: dict, centre: np.ndarray, radius: float | None) -> dict:
    """Only the Gaussians within radius of centre (all if radius is None)."""
    if radius is None:
        return splats
    keep = torch.linalg.norm(splats["means"] - torch.as_tensor(centre, dtype=torch.float32), dim=1) < radius
    return {k: v[keep] for k, v in splats.items()}


def orbit_defaults(cameras: Path | None, centre: np.ndarray, radius: float) -> tuple[float, float, float]:
    """(distance, elevation, azimuth in degrees) around centre.

    With cameras: the photo whose elevation is closest to the median, so the view starts where a
    photo was taken (a model trained on full photos only shows clean background from there).
    Without: 3.5 radii at 30 degrees elevation.
    """
    if cameras is None:
        return 3.5 * radius, 30.0, -90.0
    C = np.array([-f["R"].T @ f["t"] for f in load_cameras(cameras)["frames"]]) - centre
    dist = np.linalg.norm(C, axis=1)
    elev = np.degrees(np.arcsin(C[:, 2] / dist))
    i = int(np.argmin(np.abs(elev - np.median(elev))))
    return float(dist[i]), float(elev[i]), float(np.degrees(np.arctan2(C[i, 1], C[i, 0])))


def look_at(C: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """World -> camera pose (OpenCV axes) for a camera at C looking at target, world Z up."""
    f = target - C
    f /= np.linalg.norm(f)
    r = np.cross(f, [0.0, 0.0, 1.0])
    r /= np.linalg.norm(r)
    R = np.stack([r, np.cross(f, r), f])
    return R, -R @ C


def cmd_video(a) -> None:
    splats = load_ply(a.ply)
    centre, radius = object_frame(splats, a.cameras)
    splats = crop(splats, centre, a.crop_radius)
    dist, elev, _ = orbit_defaults(a.cameras, centre, radius)
    dist, elev = a.distance or dist, a.elevation if a.elevation is not None else elev
    w, h = a.size
    f = 0.35 * h * dist / radius
    K = np.array([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1]])
    dev = pick_device(a.device)
    sp = {k: v.to(dev) for k, v in splats.items()}
    deg = sh_degree_of(splats)
    bg = torch.tensor([1.0, 1.0, 1.0] if a.bg == "white" else [0.0, 0.0, 0.0], device=dev)
    out = a.out or a.ply.with_name("turntable.mp4")
    if shutil.which("ffmpeg"):
        proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                                 "-s", f"{w}x{h}", "-r", str(a.fps), "-i", "-", "-c:v", "libx264", "-pix_fmt",
                                 "yuv420p", "-crf", "18", str(out)], stdin=subprocess.PIPE)
        write, close = proc.stdin.write, lambda: (proc.stdin.close(), proc.wait())
    else:
        vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (w, h))
        write, close = lambda b: vw.write(np.frombuffer(b, np.uint8).reshape(h, w, 3)), vw.release
    el = np.radians(elev)
    f32 = lambda x: torch.as_tensor(x, dtype=torch.float32, device=dev)  # noqa: E731
    with torch.no_grad():
        for i in range(a.frames):
            az = 2 * np.pi * i / a.frames
            C = centre + dist * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
            R, t = look_at(C, centre)
            img = render(sp, f32(K), f32(R), f32(t), w, h, deg, bg)["image"]
            rgb8 = (img.clamp(0, 1) * 255 + 0.5).byte().cpu().numpy()
            write(np.ascontiguousarray(rgb8[..., ::-1]).tobytes())
    close()
    print(f"wrote {out} ({a.frames} frames, {w}x{h}, distance {dist:.0f}, elevation {elev:.0f} deg)")


def cmd_viewer(a) -> None:
    splats = load_ply(a.ply)
    centre, radius = object_frame(splats, a.cameras)
    splats = crop(splats, centre, a.crop_radius)
    dist, elev, azim = orbit_defaults(a.cameras, centre, radius)
    alpha = torch.sigmoid(splats["opacities"])
    keep = alpha >= 1 / 255
    cov = covariance3d(splats["quats"][keep], splats["scales"][keep])
    xyz = splats["means"][keep]
    pos_cov = torch.cat([xyz, cov[:, 0, :], cov[:, 1, 1:], cov[:, 2, 2:]], dim=1)  # x y z, xx xy xz, yy yz, zz
    rgb = (0.5 + SH_C0 * splats["sh0"][keep, 0]).clamp(0, 1)
    rgba = (torch.cat([rgb, alpha[keep, None]], dim=1) * 255 + 0.5).byte()
    meta = {"n": int(keep.sum()), "center": centre.tolist(), "distance": dist, "elevation": elev,
            "azimuth": azim, "fov": 40.0, "radius": radius}
    poscov_b64 = base64.b64encode(pos_cov.numpy().astype("<f4").tobytes()).decode()
    rgba_b64 = base64.b64encode(rgba.numpy().tobytes()).decode()
    out = a.out or a.ply.with_name("viewer.html")
    if out.suffix == ".js":  # data only, for presentation/splat-viewer.js (a <script> also loads from file://)
        out.write_text("window.SPLATS = " + json.dumps({"meta": meta, "poscov": poscov_b64, "rgba": rgba_b64}) + ";\n")
    else:
        out.write_text(VIEWER_HTML.replace("__META__", json.dumps(meta))
                       .replace("__POSCOV__", poscov_b64).replace("__RGBA__", rgba_b64))
    print(f"wrote {out} ({meta['n']} splats, {out.stat().st_size / 1e6:.1f} MB)")


VIEWER_HTML = r"""<!doctype html>
<html><head><meta charset="utf-8"><title>Gaussian splats</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
html, body { margin: 0; height: 100%; overflow: hidden; background: #202124; }
canvas { width: 100%; height: 100%; display: block; touch-action: none; }
#info { position: fixed; left: 12px; bottom: 10px; color: #9aa0a6; font: 12px system-ui, sans-serif; }
</style></head>
<body><canvas id="c"></canvas>
<div id="info">drag: rotate &middot; right-drag or shift-drag: pan &middot; wheel: zoom &middot; B: background &middot; R: reset</div>
<script>
const META = __META__;
const bytes = s => { const b = atob(s), u = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) u[i] = b.charCodeAt(i); return u.buffer; };
const N = META.n;
const DATA = new Float32Array(bytes("__POSCOV__"));   // per splat: x y z, xx xy xz, yy yz, zz
const RGBA = new Uint8Array(bytes("__RGBA__"));

const canvas = document.getElementById("c");
const gl = canvas.getContext("webgl2", { antialias: false });
if (!gl) document.body.innerHTML = "<p style='color:#eee;font:16px sans-serif;padding:2em'>WebGL2 is not available.</p>";

const VS = `#version 300 es
precision highp float;
in vec2 corner;
in vec3 center; in vec3 covA; in vec3 covB; in vec4 color;
uniform mat4 view; uniform float focal; uniform vec2 viewport;
out vec4 vColor; out vec2 vPos;
void main() {
  vec4 cam = view * vec4(center, 1.0);
  float z = cam.z;
  if (z < 10.0) { gl_Position = vec4(0.0, 0.0, 2.0, 1.0); return; }   // near plane, mm (as pgm.splats.render)
  mat3 S = mat3(covA.x, covA.y, covA.z, covA.y, covB.x, covB.y, covA.z, covB.y, covB.z);
  // Jacobian at a clamped direction (as in pgm.splats.project): splats far outside the view would get huge ellipses.
  vec2 lim = 0.65 * viewport / focal;
  vec2 t = clamp(cam.xy / z, -lim, lim);
  mat3 J = mat3(focal / z, 0.0, 0.0, 0.0, focal / z, 0.0, -focal * t.x / z, -focal * t.y / z, 0.0);
  mat3 M = J * mat3(view);
  mat3 C = M * S * transpose(M);
  float a = C[0][0] + 0.3, b = C[0][1], c = C[1][1] + 0.3;
  float mid = 0.5 * (a + c), rad = length(vec2(0.5 * (a - c), b));
  float l1 = mid + rad, l2 = max(mid - rad, 0.1);
  vec2 v1 = abs(b) > 1e-6 ? normalize(vec2(b, l1 - a)) : (a >= c ? vec2(1.0, 0.0) : vec2(0.0, 1.0));
  vec2 v2 = vec2(-v1.y, v1.x);
  float k = sqrt(2.0 * log(max(255.0 * color.a, 1.0)));   // ellipse where alpha drops to 1/255
  // Quads millions of pixels wide (floaters right next to the camera) break GPU clipping and fill the screen.
  if (k * sqrt(l1) > 4.0 * max(viewport.x, viewport.y)) { gl_Position = vec4(0.0, 0.0, 2.0, 1.0); return; }
  vec2 px = focal * cam.xy / z + 0.5 * viewport + corner.x * k * sqrt(l1) * v1 + corner.y * k * sqrt(l2) * v2;
  gl_Position = vec4(2.0 * px.x / viewport.x - 1.0, 1.0 - 2.0 * px.y / viewport.y, 0.0, 1.0);
  vColor = color;
  vPos = corner * k;
}`;
const FS = `#version 300 es
precision highp float;
in vec4 vColor; in vec2 vPos; out vec4 frag;
void main() {
  float a = min(0.99, vColor.a * exp(-0.5 * dot(vPos, vPos)));
  if (a < 1.0 / 255.0) discard;
  frag = vec4(vColor.rgb * a, a);
}`;
function shader(type, src) {
  const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
  return s;
}
const prog = gl.createProgram();
gl.attachShader(prog, shader(gl.VERTEX_SHADER, VS)); gl.attachShader(prog, shader(gl.FRAGMENT_SHADER, FS));
gl.linkProgram(prog);
if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
gl.useProgram(prog);

const vao = gl.createVertexArray(); gl.bindVertexArray(vao);
const cornerBuf = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, cornerBuf);
gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
let loc = gl.getAttribLocation(prog, "corner"); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
const dataBuf = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, dataBuf);
[["center", 0], ["covA", 12], ["covB", 24]].forEach(([name, off]) => {
  const l = gl.getAttribLocation(prog, name); gl.enableVertexAttribArray(l);
  gl.vertexAttribPointer(l, 3, gl.FLOAT, false, 36, off); gl.vertexAttribDivisor(l, 1);
});
const colorBuf = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, colorBuf);
loc = gl.getAttribLocation(prog, "color"); gl.enableVertexAttribArray(loc);
gl.vertexAttribPointer(loc, 4, gl.UNSIGNED_BYTE, true, 0, 0); gl.vertexAttribDivisor(loc, 1);
const uView = gl.getUniformLocation(prog, "view"), uFocal = gl.getUniformLocation(prog, "focal"),
      uViewport = gl.getUniformLocation(prog, "viewport");
gl.disable(gl.DEPTH_TEST); gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);

// Orbit camera around META.center, world Z up.
const cam = {};
const reset = () => Object.assign(cam, { target: META.center.slice(), dist: META.distance,
  az: META.azimuth * Math.PI / 180, el: META.elevation * Math.PI / 180 });
reset();
function viewMatrix() {
  const ce = Math.cos(cam.el), C = [0, 1, 2].map(i => cam.target[i] + cam.dist * [ce * Math.cos(cam.az), ce * Math.sin(cam.az), Math.sin(cam.el)][i]);
  const norm = v => { const l = Math.hypot(...v); return v.map(x => x / l); };
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const f = norm(cam.target.map((x, i) => x - C[i])), r = norm(cross(f, [0, 0, 1])), d = cross(f, r);
  const t = [r, d, f].map(row => -(row[0] * C[0] + row[1] * C[1] + row[2] * C[2]));
  return { m: new Float32Array([r[0], d[0], f[0], 0, r[1], d[1], f[1], 0, r[2], d[2], f[2], 0, t[0], t[1], t[2], 1]), r, d, f, t };
}

// Back-to-front order: counting sort on the camera depth (16-bit buckets).
const sorted = new Float32Array(N * 9), sortedRgba = new Uint8Array(N * 4), depth = new Float32Array(N),
      keys = new Uint32Array(N), counts = new Uint32Array(65536), order = new Uint32Array(N);
function sortSplats(v) {
  let lo = Infinity, hi = -Infinity;
  for (let i = 0; i < N; i++) {
    const z = v.f[0] * DATA[9 * i] + v.f[1] * DATA[9 * i + 1] + v.f[2] * DATA[9 * i + 2];
    depth[i] = z; if (z < lo) lo = z; if (z > hi) hi = z;
  }
  const s = 65535 / Math.max(hi - lo, 1e-6);
  counts.fill(0);
  for (let i = 0; i < N; i++) { keys[i] = ((hi - depth[i]) * s) | 0; counts[keys[i]]++; }   // far first
  for (let i = 1; i < 65536; i++) counts[i] += counts[i - 1];
  for (let i = N - 1; i >= 0; i--) order[--counts[keys[i]]] = i;
  for (let j = 0; j < N; j++) {
    const i = order[j];
    sorted.set(DATA.subarray(9 * i, 9 * i + 9), 9 * j);
    sortedRgba.set(RGBA.subarray(4 * i, 4 * i + 4), 4 * j);
  }
  gl.bindBuffer(gl.ARRAY_BUFFER, dataBuf); gl.bufferData(gl.ARRAY_BUFFER, sorted, gl.DYNAMIC_DRAW);
  gl.bindBuffer(gl.ARRAY_BUFFER, colorBuf); gl.bufferData(gl.ARRAY_BUFFER, sortedRgba, gl.DYNAMIC_DRAW);
}

let bg = [0.125, 0.129, 0.141], dirty = true;
function frame() {
  if (dirty) {
    dirty = false;
    const dpr = window.devicePixelRatio || 1, w = Math.round(canvas.clientWidth * dpr), h = Math.round(canvas.clientHeight * dpr);
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    const v = viewMatrix();
    sortSplats(v);
    gl.viewport(0, 0, w, h);
    gl.clearColor(bg[0], bg[1], bg[2], 1); gl.clear(gl.COLOR_BUFFER_BIT);
    gl.uniformMatrix4fv(uView, false, v.m);
    gl.uniform1f(uFocal, 0.5 * h / Math.tan(META.fov * Math.PI / 360));
    gl.uniform2f(uViewport, w, h);
    gl.bindVertexArray(vao);
    gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, N);
  }
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);

let drag = null;
canvas.addEventListener("contextmenu", e => e.preventDefault());
canvas.addEventListener("pointerdown", e => { drag = { x: e.clientX, y: e.clientY, pan: e.button === 2 || e.shiftKey }; canvas.setPointerCapture(e.pointerId); });
canvas.addEventListener("pointerup", () => drag = null);
canvas.addEventListener("pointermove", e => {
  if (!drag) return;
  const dx = e.clientX - drag.x, dy = e.clientY - drag.y; drag.x = e.clientX; drag.y = e.clientY;
  if (drag.pan) {
    const v = viewMatrix(), s = cam.dist * 2 * Math.tan(META.fov * Math.PI / 360) / canvas.clientHeight;
    for (let i = 0; i < 3; i++) cam.target[i] -= s * (dx * v.r[i] + dy * v.d[i]);
  } else {
    cam.az -= dx * 0.008;
    cam.el = Math.max(-1.5, Math.min(1.5, cam.el + dy * 0.008));
  }
  dirty = true;
});
canvas.addEventListener("wheel", e => { e.preventDefault(); cam.dist *= Math.exp(e.deltaY * 0.001); dirty = true; }, { passive: false });
window.addEventListener("keydown", e => {
  if (e.key === "b" || e.key === "B") { bg = bg[0] > 0.5 ? [0.125, 0.129, 0.141] : [1, 1, 1]; dirty = true; }
  if (e.key === "r" || e.key === "R") { reset(); dirty = true; }
});
window.addEventListener("resize", () => dirty = true);
</script></body></html>
"""


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("video", help="turntable video")
    p.add_argument("ply", type=Path)
    p.add_argument("--cameras", type=Path, help="cameras.json for the default distance and elevation")
    p.add_argument("--out", type=Path)
    p.add_argument("--frames", type=int, default=120)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--size", type=int, nargs=2, default=(960, 720), metavar=("W", "H"))
    p.add_argument("--distance", type=float)
    p.add_argument("--elevation", type=float, help="degrees")
    p.add_argument("--bg", choices=("white", "black"), default="white")
    p.add_argument("--crop-radius", type=float, help="keep only Gaussians this close to the object centre (mm)")
    p.add_argument("--device", default="auto")
    p.set_defaults(func=cmd_video)

    p = sub.add_parser("viewer", help="self-contained WebGL viewer (HTML)")
    p.add_argument("ply", type=Path)
    p.add_argument("--cameras", type=Path, help="cameras.json for the initial view (centre, distance, elevation)")
    p.add_argument("--crop-radius", type=float, help="keep only Gaussians this close to the object centre (mm)")
    p.add_argument("--out", type=Path, help="viewer.html (default, next to the .ply), or a .js file with only the data")
    p.set_defaults(func=cmd_viewer)

    a = ap.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
